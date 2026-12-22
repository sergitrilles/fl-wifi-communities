# ============================
# 24. SECTION 24 (runs after the setup cell of section 22: PRED, ext_sec22, DEV, helpers)
# ============================
# E1: LOCAL-COM variants d (same K/router/inference/tau as the extended FC AND the same overlap delta for the
#     training communities) and e (d + own hyperparameter search on validation, grid of variant c plus the
#     layers/lr (or k/p/weights) of the extended FC). Bootstrap FC_ext - LOCAL-COM_{b,d,e}, 10000 resamples.
# E3: leave-one-device-out with the RSSI standardization and the K-means communities refitted without the
#     excluded device (TUJI, TUT; coordinates); router accuracy for TUJI device 5 at K = 2, 4, 7.
# X:  seeds of the reference and extended configurations (sd with ddof=1) and the families chosen (for the stability check).
import time as _t
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
SEC24_DIR = os.path.join(dir_results, "sec24")
os.makedirs(SEC24_DIR, exist_ok=True)
SEC24_B = 10000
SEC24_PARTS = os.environ.get("SEC24_PARTS", "E1,E3,X").split(",")
T_SEC24 = {}


def save_sec24(table, name):
    table = pd.DataFrame(table)
    table.insert(0, "dataset", PUB_DATASET)
    table.to_csv(os.path.join(SEC24_DIR, name), index=False)
    print(f"{name}: {len(table)} rows")
    return table


# ---------------------------------------------------------------- bootstrap (identical to section 23)
_, INV3 = np.unique(GROUP["test"], return_inverse=True)
G3 = INV3.max() + 1
W3 = np.random.default_rng(SEC22_SEED_BOOT).multinomial(G3, np.full(G3, 1 / G3), size=SEC24_B).astype(float)
NN3 = W3 @ np.bincount(INV3, minlength=G3).astype(float)


def resample3(task_name, pred):
    e = errors_of(task_name, "test", pred)
    if task_name == "coordinates":
        return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W3 @ np.bincount(INV3, e ** 2, minlength=G3)) / NN3)
    return float(np.mean(e)), (W3 @ np.bincount(INV3, e, minlength=G3)) / NN3


def p_boot3(d):
    return float(min(1.0, max(1.0 / SEC24_B, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))))


def summary_diff3(task_name, A, B_):
    scale_f = 1.0 if task_name == "coordinates" else 100.0
    d = (A[1] - B_[1]) * scale_f
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"unit": "m" if task_name == "coordinates" else "points FDR", "estimate": (A[0] - B_[0]) * scale_f,
            "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0), "p_bootstrap": p_boot3(d),
            "value_a": A[0], "value_b": B_[0]}


# ---------------------------------------------------------------- local baselines
def empty3(task_name, s):
    return np.zeros((len(XS[s]), 2)) if task_name == "coordinates" else np.zeros(len(XS[s]), dtype=int)


def local_dev3(model_name, task_name, p):
    loc = {c: create_model(model_name, task_name, p).fit(XS["train"][CLIENT_TRAIN == c], Y[task_name]["train"][CLIENT_TRAIN == c]) for c in CLIENTS}
    out = {}
    for s in ("val", "test"):
        pr = empty3(task_name, s)
        for c in CLIENTS:
            sel = DEV[s] == c
            if sel.any():
                pr[sel] = loc[c].predict(XS[s][sel])
        out[s] = pr
    del loc
    return out


def local_com3(model_name, task_name, p, k, pdev, router="central", mode="hard", tau=None, overlap=0.0):
    """LOCAL-COM: one model per (community, device) with >= MIN_SAMPLES_CLUSTER samples; the training community
    is the overlapped zone of masks_zone(k, overlap) (overlap = 0: base communities = variant b). LOCAL-DEV plays
    the global model (fallback below tau and for (community, device) pairs without a model).
    Also returns the share of queries answered by the fallback (hard/threshold: share of queries; soft: mean
    probability mass given to communities without a model for the query device; and the share by argmax)."""
    masks = masks_zone(k, overlap)
    mods = {}
    for cc in range(k):
        for c in CLIENTS:
            sel = masks[cc] & (CLIENT_TRAIN == c)
            if sel.sum() >= MIN_SAMPLES_CLUSTER:
                mods[(cc, c)] = create_model(model_name, task_name, p).fit(XS["train"][sel], Y[task_name]["train"][sel])
    R = router_proba(k, router)
    out = {}
    for s in ("val", "test"):
        Z = {}
        for cc in range(k):
            z = np.array(pdev[s], copy=True)
            for c in CLIENTS:
                if (cc, c) in mods:
                    sel = DEV[s] == c
                    if sel.any():
                        z[sel] = mods[(cc, c)].predict(XS[s][sel])
            Z[cc] = z
        out[s] = combine({"global": pdev[s], "zones": Z}, R[s], task_name, mode, tau)
        P = R[s]
        no_model = np.array([[(cc, DEV[s][i]) not in mods for cc in range(k)] for i in range(len(P))])
        am = P.argmax(1)
        resp_am = no_model[np.arange(len(P)), am]
        if mode == "threshold":
            resp_am = resp_am | (P.max(1) < tau)
        out[f"pct_fallback_argmax_{s}"] = 100 * float(resp_am.mean())
        out[f"pct_fallback_{s}"] = 100 * float((P * no_model).sum(1).mean()) if mode == "soft" else out[f"pct_fallback_argmax_{s}"]
    out["n_models"] = len(mods)
    out["n_train_per_model_mean"] = float(np.mean([int((masks[cc] & (CLIENT_TRAIN == c)).sum()) for cc, c in mods])) if mods else 0.0
    del mods
    return out


def params_mcw1_3(task_name):
    return dict(BEST[("xgboost", task_name)]["params"], min_child_weight=1)


def grid_c(model_name, task_name):
    base = dict(BEST[(model_name, task_name)]["params"])
    if model_name == "knn":
        return [{"k": a, "p": b, "weights": w} for a, b, w in itertools.product([1, 3, 5, 7, 11], [1, 2], ["uniform", "distance"])]
    if model_name == "xgboost":
        return [dict(base, max_depth=a, min_child_weight=b, n_estimators=c, learning_rate=d)
                for a, b, c, d in itertools.product([3, 6], [1, 5], [200, 500], [0.05, 0.1])]
    return [dict(base, hidden=h, lr=l) for h, l in itertools.product(["128-64", "256-128"], [1e-3, 3e-3])]


def candidate_fc(model_name, task_name, fam):
    """Local configuration that mirrors the extended FC: MLP = CG params with the hidden layers and lr of the
    federated model; KNN = k/p/weights of the federated KNN; XGBoost = CG with min_child_weight = 1."""
    pf = dict(BEST_FED[(model_name, task_name)]["params"])
    pf.update(fam.get("params", {}) if isinstance(fam, dict) else {})
    if model_name == "mlp":
        return dict(BEST[(model_name, task_name)]["params"], hidden=pf["hidden"], lr=float(pf["lr"]))
    if model_name == "knn":
        return {"k": int(pf["k"]), "p": int(pf["p"]), "weights": pf["weights"]}
    return params_mcw1_3(task_name)


def fam_of(b):
    return b["fam"] if isinstance(b["fam"], dict) else json.loads(b["fam"])


# ---------------------------------------------------------------- E1
if "E1" in SEC24_PARTS:
    t0 = _t.perf_counter()
    SEC22_BASE3 = joblib.load(os.path.join(SEC22_DIR, "baselines_pred.joblib"))
    rows1, grid_rows = [], []
    key_v = lambda task_name, pr: metric_err(task_name, errors_of(task_name, "val", pr))
    order = sorted(itertools.product(MODELS, TASKS), key=lambda mt: (mt[0] != "mlp", mt[1] != "coordinates"))
    for model_name, task_name in order:
        bfc = candidates(ext_sec22, model_name, task_name, "FC").iloc[0]
        fam = fam_of(bfc)
        trn = str(bfc["training"])
        delta = float(trn.replace("overlap", "")) if trn.startswith("overlap") else 0.0
        k_b, r_b, mode_b, tau_b = int(bfc["K"]), bfc["router"], str(bfc["inference"]).split("@")[0], _tau(bfc)
        info = {"K": k_b, "router": r_b, "inference": bfc["inference"], "tau": tau_b, "overlap_FC_extended": delta,
                "training_FC_extended": trn, "family_FC_extended": bfc["family"],
                "option_not_replicated": trn if trn in ("fine_tune", "hp_own") else ""}
        A_fc = resample3(task_name, PRED[(model_name, task_name, "FC", "extended")][1])
        p_b = params_mcw1_3(task_name) if model_name == "xgboost" else BEST[(model_name, task_name)]["params"]
        pdev_b = local_dev3(model_name, task_name, p_b) if model_name == "xgboost" else SEC22_BASE3[(model_name, task_name, "LOCAL-DEV")]
        res = {}
        for var, sol in (("b", 0.0), ("d", delta)):
            if var == "d" and delta == 0.0:
                res["d"] = res["b"]
                continue
            res[var] = local_com3(model_name, task_name, p_b, k_b, pdev_b, r_b, mode_b, tau_b, sol)
        grid = grid_c(model_name, task_name)
        cfc = candidate_fc(model_name, task_name, fam)
        if json.dumps(cfc, sort_keys=True) not in {json.dumps(g, sort_keys=True) for g in grid}:
            grid = grid + [cfc]
        best_e = None
        for p in grid:
            pdv = local_dev3(model_name, task_name, p)
            pcm = local_com3(model_name, task_name, p, k_b, pdv, r_b, mode_b, tau_b, delta)
            vc = key_v(task_name, pcm["val"])
            grid_rows.append({"task": task_name, "model": model_name, "params": json.dumps(p), "is_config_FC": p == cfc,
                        "overlap": delta, "val_LOCAL-COM_e": vc, "test_LOCAL-COM_e": metric_err(task_name, errors_of(task_name, "test", pcm["test"])),
                        "pct_fallback_test": pcm["pct_fallback_test"]})
            if best_e is None or best_one(task_name, vc, best_e[0]):
                best_e = (vc, p, pcm)
            gc.collect()
        res["e"] = best_e[2]
        for var in ("b", "d", "e"):
            r = res[var]
            rows1.append({"task": task_name, "model": model_name, "comparison": "FC_extended-LOCAL-COM", "variant_local": var,
                           **summary_diff3(task_name, A_fc, resample3(task_name, r["test"])), "val_local": key_v(task_name, r["val"]),
                           "val_FC_extended": float(bfc[f"val_{KEY_SELECTION[task_name][0]}"]),
                           "params_local": json.dumps(best_e[1]) if var == "e" else ("CG+mcw1" if model_name == "xgboost" else "CG"),
                           "overlap_local": 0.0 if var == "b" else delta, "pct_fallback_test": r["pct_fallback_test"],
                           "pct_fallback_argmax_test": r["pct_fallback_argmax_test"], "pct_fallback_val": r["pct_fallback_val"],
                           "n_models_local": r["n_models"], "n_train_per_model_mean": r["n_train_per_model_mean"],
                           "e_chooses_config_FC": (best_e[1] == cfc) if var == "e" else None, **info})
        print(f"[E1] {model_name}/{task_name} done ({(_t.perf_counter() - t0) / 60:.1f} min)", flush=True)
    save_sec24(rows1, "bootstrap_local_d_e.csv")
    save_sec24(grid_rows, "grid_local_e.csv")
    T_SEC24["E1_s"] = _t.perf_counter() - t0

# ---------------------------------------------------------------- E3: LODO with refitted standardization and K-means
if "E3" in SEC24_PARTS and PUB_DATASET in ("TUJI", "TUT"):
    t0 = _t.perf_counter()
    task_name = "coordinates"
    X_raw3 = df[WAPS].to_numpy(dtype=np.float64)
    mask3 = np.isfinite(X_raw3) & (X_raw3 != RSSI_NOT_DETECTED)
    X_rssi3 = np.where(mask3, X_raw3, RSSI_IMPUTED)
    del X_raw3
    POS_ALL = df[["Pos_x", "Pos_y"]].to_numpy()
    rows_e, rows_r = [], []
    for d in CLIENTS:
        mtr, mva, mte = CLIENT_TRAIN != d, DEV["val"] != d, DEV["test"] == d
        gtr = idx["train"][mtr]
        sc = StandardScaler().fit(X_rssi3[gtr])
        Xn = np.hstack([sc.transform(X_rssi3), mask3.astype(np.float64)]).astype(np.float32)
        XSn = {s: Xn[idx[s]] for s in SPLITS}
        Xtr, ytr, cli_tr = XSn["train"][mtr], Y[task_name]["train"][mtr], CLIENT_TRAIN[mtr]
        Xva, yva = XSn["val"][mva], Y[task_name]["val"][mva]
        Xte = XSn["test"][mte]
        others = [c for c in CLIENTS if c != d]
        upos = df.iloc[gtr][["Pos_x", "Pos_y"]].drop_duplicates().reset_index(drop=True).to_numpy()
        CLN = {}

        def cl_n(k):
            if k not in CLN:
                CLN[k] = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=KMEANS_N_INIT).fit(upos).predict(POS_ALL).astype(int)
            return CLN[k]

        ks_r = sorted({k_ref(m, task_name, e) for m in MODELS for e in ("CC", "FC")} |
                      ({2, 4, 7} if (PUB_DATASET == "TUJI" and str(d) == "5") else set()))
        for k in ks_r:
            lab_o = CL_TRUE[k][idx["train"]][mtr]
            ro = ExtraTreesClassifier(**ROUTER_PARAMS).fit(XS["train"][mtr], lab_o)
            acc_o = float(np.mean(ro.predict(XS["test"][mte]) == CL_TRUE[k][idx["test"]][mte]))
            lab_n = cl_n(k)[idx["train"]][mtr]
            rn = ExtraTreesClassifier(**ROUTER_PARAMS).fit(Xtr, lab_n)
            acc_n = float(np.mean(rn.predict(Xte) == cl_n(k)[idx["test"]][mte]))
            rows_r.append({"device_excluded": str(d), "K": k, "router_acc_test_lodo_original": acc_o,
                            "router_acc_test_lodo_refitted": acc_n,
                            "ARI_communities_test_device": float(adjusted_rand_score(CL_TRUE[k][idx["test"]][mte], cl_n(k)[idx["test"]][mte])),
                            "n_test": int(mte.sum())})
            del ro, rn
        for model_name in MODELS:
            p, pf = BEST[(model_name, task_name)]["params"], BEST_FED[(model_name, task_name)]["params"]
            cg = create_model(model_name, task_name, p).fit(Xtr, ytr)
            fg = create_model_fed(model_name, task_name, pf).fit([(Xtr[cli_tr == c], ytr[cli_tr == c]) for c in others], Xva, yva)
            res = {"CG": (cg.predict(Xte),), "FG": (fg.predict(Xte),)}
            for strat in ("CC", "FC"):
                k = k_ref(model_name, task_name, strat)
                lab = cl_n(k)[idx["train"]][mtr]
                router = ExtraTreesClassifier(**ROUTER_PARAMS).fit(Xtr, lab)
                rv, rte = router.predict(Xva), router.predict(Xte)
                mods = {}
                for c in range(k):
                    sel = lab == c
                    if sel.sum() < MIN_SAMPLES_CLUSTER:
                        continue
                    if strat == "CC":
                        mods[c] = create_model(model_name, task_name, p).fit(Xtr[sel], ytr[sel])
                    else:
                        cz = [(Xtr[sel & (cli_tr == q)], ytr[sel & (cli_tr == q)]) for q in others if (sel & (cli_tr == q)).any()]
                        mods[c] = create_model_fed(model_name, task_name, pf).fit(cz, Xva[rv == c], yva[rv == c])
                g_resp = cg if strat == "CC" else fg
                pr, cub = predict_per_community(mods, task_name, Xte, rte, lambda g_resp=g_resp: g_resp)
                res[strat] = (pr, float(np.mean(rte == cl_n(k)[idx["test"]][mte])), float(cub.mean()))
                del router, mods
            for strat, v in res.items():
                rows_e.append({"device_excluded": str(d), "model": model_name, "task": task_name, "strategy": strat,
                                "K": k_ref(model_name, task_name, strat), "n_test": int(mte.sum()),
                                "router_acc_test": v[1] if len(v) > 1 else None, "coverage_test": v[2] if len(v) > 1 else None,
                                **metrics_sec22(task_name, "test", v[0], mte)})
            del cg, fg
            gc.collect()
            print(f"[E3] {d} {model_name} done ({(_t.perf_counter() - t0) / 60:.1f} min)", flush=True)
    save_sec24(rows_e, "lodo_refitted.csv")
    save_sec24(rows_r, "lodo_router_K.csv")
    T_SEC24["E3_s"] = _t.perf_counter() - t0

# ---------------------------------------------------------------- X: seeds (ddof = 1) and chosen families for the stability check
if "X" in SEC24_PARTS:
    ext_all = table_extended()
    rows_s, fams = [], {}
    for model_name in MODELS:
        for task_name in TASKS:
            key_name, _ = KEY_SELECTION[task_name]
            for strat in ("FG", "CC", "FC"):
                cand = candidates(ext_sec22, model_name, task_name, strat)
                if cand.empty:
                    continue
                best = cand.iloc[0]
                fams[f"{model_name}|{task_name}|{strat}"] = {"fam": fam_of(best) if strat != "CC" else None, "training": best["training"],
                                                    "K": None if pd.isna(best.get("K")) else int(best["K"]), "router": best.get("router"),
                                                    "inference": best.get("inference"), "tau": _tau(best),
                                                    "family": best["family"], "val": float(best[f"val_{key_name}"]), "test": float(best[f"test_{key_name}"])}
                rv_ref = predictions_reference(model_name, task_name, strat)[0]
                eq, kind_eq = row_reference_equivalent(cand, model_name, task_name, strat, metric_err(task_name, errors_of(task_name, "val", rv_ref)))
                for origin, r in (("reference_equivalent", eq), ("selected", best)):
                    if r is None:
                        continue
                    m = ((ext_all["model"] == model_name) & (ext_all["task"] == task_name) & (ext_all["strategy"] == strat) &
                         (ext_all["family"] == r["family"]) & (ext_all["training"] == r["training"]) &
                         (ext_all["K"].fillna(-1) == (r["K"] if pd.notna(r.get("K")) else -1)) &
                         (ext_all["router"].fillna("-") == (r["router"] if isinstance(r.get("router"), str) else "-")) &
                         (ext_all["inference"].fillna("-") == (r["inference"] if isinstance(r.get("inference"), str) else "-")))
                    t = ext_all[m].drop_duplicates("seed")
                    v = t[f"test_{key_name}"].to_numpy(dtype=float)
                    rows_s.append({"model": model_name, "task": task_name, "strategy": strat, "origin": origin,
                                    "kind_reference": kind_eq if origin != "selected" else "", "config": f"{r['family']} | {r['training']}",
                                    "seeds": json.dumps(sorted(int(s) for s in t["seed"])), "n_seeds": len(v),
                                    "test_mean": float(v.mean()) if len(v) else np.nan,
                                    "sd_ddof0": float(v.std(ddof=0)) if len(v) else np.nan,
                                    "sd_ddof1": float(v.std(ddof=1)) if len(v) > 1 else np.nan, "metric": key_name})
    save_sec24(rows_s, "seeds_ddof1.csv")
    json.dump(fams, open(os.path.join(SEC24_DIR, "chosen_families.json"), "w"), indent=1, default=str)

json.dump(T_SEC24, open(os.path.join(SEC24_DIR, "times.json"), "w"), indent=2)
print("Section 24 done:", SEC24_PARTS, T_SEC24)
