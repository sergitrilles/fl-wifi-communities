# ============================
# 23. SECTION 23 (runs after the setup cell of section 22: PRED, ext_sec22, DEV, helpers)
# ============================
# 1) bootstrap of the extended FG/FC versus the local baselines (a: existing, b: same K/router/inference as the
#    extended FC, c: own small hyperparameter search chosen on validation)
# 2) the section 22 bootstrap with 10000 resamples and p-values (Holm is applied afterwards over the 5 datasets)
# 3) real communication: federated KNN per query (participating clients only) and cyclic XGBoost (bytes of the
#    serialized booster per visit)
# 4) extras: TUJI leave-one-device-out per device, UJI FC-MLP floor K=3/K=4
import time as _t
SEC23_DIR = os.path.join(dir_results, "sec23")
os.makedirs(SEC23_DIR, exist_ok=True)
SEC23_B = 10000
SEC23_PARTS = os.environ.get("SEC23_PARTS", "1,2,3,X").split(",")
T_SEC23 = {}


def save_sec23(table, name):
    table = pd.DataFrame(table)
    table.insert(0, "dataset", PUB_DATASET)
    table.to_csv(os.path.join(SEC23_DIR, name), index=False)
    print(f"{name}: {len(table)} rows")
    return table


# ---------------------------------------------------------------- bootstrap with 10000 resamples by reference position
_, INV2 = np.unique(GROUP["test"], return_inverse=True)
G2 = INV2.max() + 1
W2 = np.random.default_rng(SEC22_SEED_BOOT).multinomial(G2, np.full(G2, 1 / G2), size=SEC23_B).astype(float)
NN2 = W2 @ np.bincount(INV2, minlength=G2).astype(float)


def resample2(task_name, pred):
    e = errors_of(task_name, "test", pred)
    if task_name == "coordinates":
        return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W2 @ np.bincount(INV2, e ** 2, minlength=G2)) / NN2)
    return float(np.mean(e)), (W2 @ np.bincount(INV2, e, minlength=G2)) / NN2


def p_boot(d):
    return float(min(1.0, max(1.0 / SEC23_B, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))))


def summary_diff(task_name, A, B_):
    scale_f = 1.0 if task_name == "coordinates" else 100.0
    d = (A[1] - B_[1]) * scale_f
    lo, hi = np.percentile(d, [2.5, 97.5])
    rel = 100 * (A[1] - B_[1]) / B_[1]
    rlo, rhi = np.percentile(rel, [2.5, 97.5])
    return {"unit": "m" if task_name == "coordinates" else "points FDR", "estimate": (A[0] - B_[0]) * scale_f,
            "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0), "p_bootstrap": p_boot(d),
            "estimate_rel_%": 100 * (A[0] - B_[0]) / B_[0], "ci_rel_low_%": rlo, "ci_rel_high_%": rhi,
            "value_a": A[0], "value_b": B_[0]}


# ---------------------------------------------------------------- local baselines
SEC22_BASE = joblib.load(os.path.join(SEC22_DIR, "baselines_pred.joblib"))      # LOCAL-DEV / LOCAL-COM of section 22 (B)


def empty(task_name, s):
    return np.zeros((len(XS[s]), 2)) if task_name == "coordinates" else np.zeros(len(XS[s]), dtype=int)


def local_dev(model_name, task_name, p):
    """LOCAL-DEV: one model per device; each query is answered by the model of its own device."""
    loc = {c: create_model(model_name, task_name, p).fit(XS["train"][CLIENT_TRAIN == c], Y[task_name]["train"][CLIENT_TRAIN == c]) for c in CLIENTS}
    out = {}
    for s in ("val", "test"):
        pr = empty(task_name, s)
        for c in CLIENTS:
            sel = DEV[s] == c
            if sel.any():
                pr[sel] = loc[c].predict(XS[s][sel])
        out[s] = pr
    out["sin_model"] = int((~np.isin(DEV["test"], CLIENTS)).sum())
    del loc
    return out


def local_com(model_name, task_name, p, k, pdev, router="central", mode="hard", tau=None):
    """LOCAL-COM: one model per (community, device) with >= MIN_SAMPLES_CLUSTER samples, LOCAL-DEV otherwise.
    The community comes from the given router and inference rule (combine: hard / threshold / soft), with LOCAL-DEV
    in the role of the global model (fallback below the threshold and for communities without a model)."""
    lab = CL_TRUE[k][idx["train"]]
    mods = {}
    for cc in range(k):
        for c in CLIENTS:
            sel = (lab == cc) & (CLIENT_TRAIN == c)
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
    out["n_models"] = len(mods)
    del mods
    return out


def params_mcw1(task_name):
    return dict(BEST[("xgboost", task_name)]["params"], min_child_weight=1)


def grid_local(model_name, task_name):
    base = dict(BEST[(model_name, task_name)]["params"])
    if model_name == "knn":
        return [{"k": a, "p": b, "weights": w} for a, b, w in itertools.product([1, 3, 5, 7, 11], [1, 2], ["uniform", "distance"])]
    if model_name == "xgboost":
        return [dict(base, max_depth=a, min_child_weight=b, n_estimators=c, learning_rate=d)
                for a, b, c, d in itertools.product([3, 6], [1, 5], [200, 500], [0.05, 0.1])]
    return [dict(base, hidden=h, lr=l) for h, l in itertools.product(["128-64", "256-128"], [1e-3, 3e-3])]


XGB_MCW1 = {}
if "1" in SEC23_PARTS or "2" in SEC23_PARTS:
    t0 = _t.perf_counter()
    for task_name in TASKS:
        pd_ = local_dev("xgboost", task_name, params_mcw1(task_name))
        k = k_ref("xgboost", task_name, "FC")
        pc_ = local_com("xgboost", task_name, params_mcw1(task_name), k, pd_)
        XGB_MCW1[(task_name, "LOCAL-DEV")], XGB_MCW1[(task_name, "LOCAL-COM")] = pd_, pc_
        print(f"[mcw1] {task_name}: test LOCAL-DEV {metric_err(task_name, errors_of(task_name, 'test', pd_['test'])):.4f}  "
              f"LOCAL-COM {metric_err(task_name, errors_of(task_name, 'test', pc_['test'])):.4f}")
    T_SEC23["xgb_mcw1_s"] = _t.perf_counter() - t0


def base_local(model_name, task_name, name):
    """Variant (a): existing baseline (XGBoost: min_child_weight = 1)."""
    if model_name == "xgboost":
        return XGB_MCW1[(task_name, name)]
    return SEC22_BASE[(model_name, task_name, name)]


# ---------------------------------------------------------------- 1. extended FG/FC versus local baselines
if "1" in SEC23_PARTS:
    t0 = _t.perf_counter()
    rows1, sel_c = [], []
    key_v = lambda task_name, pr: metric_err(task_name, errors_of(task_name, "val", pr))
    for model_name in MODELS:
        for task_name in TASKS:
            key_name, opt_direction = KEY_SELECTION[task_name]
            fg = PRED[(model_name, task_name, "FG", "extended")]
            fc = PRED[(model_name, task_name, "FC", "extended")]
            bfc = candidates(ext_sec22, model_name, task_name, "FC").iloc[0]
            k_b, r_b, mode_b, tau_b = int(bfc["K"]), bfc["router"], str(bfc["inference"]).split("@")[0], _tau(bfc)
            info_b = {"K_b": k_b, "router_b": r_b, "inference_b": bfc["inference"], "training_FC_extended": bfc["training"],
                      "family_FC_extended": bfc["family"], "K_a": k_ref(model_name, task_name, "FC")}
            A_fg, A_fc = resample2(task_name, fg[1]), resample2(task_name, fc[1])
            # (a)
            loc_dev, loc_com = base_local(model_name, task_name, "LOCAL-DEV"), base_local(model_name, task_name, "LOCAL-COM")
            rows1.append({"task": task_name, "model": model_name, "comparison": "FG_extended-LOCAL-DEV", "variant_local": "a",
                           **summary_diff(task_name, A_fg, resample2(task_name, loc_dev["test"])), "val_local": key_v(task_name, loc_dev["val"]),
                           "params_local": "CG" + ("+mcw1" if model_name == "xgboost" else "")})
            rows1.append({"task": task_name, "model": model_name, "comparison": "FC_extended-LOCAL-COM", "variant_local": "a",
                           **summary_diff(task_name, A_fc, resample2(task_name, loc_com["test"])), "val_local": key_v(task_name, loc_com["val"]),
                           "params_local": "CG" + ("+mcw1" if model_name == "xgboost" else ""), **info_b,
                           "note": "K and central hard router of the reference FC"})
            # (b) same K, router and inference rule as the extended FC
            p_b = params_mcw1(task_name) if model_name == "xgboost" else BEST[(model_name, task_name)]["params"]
            pdev_b = XGB_MCW1[(task_name, "LOCAL-DEV")] if model_name == "xgboost" else SEC22_BASE[(model_name, task_name, "LOCAL-DEV")]
            lb = local_com(model_name, task_name, p_b, k_b, pdev_b, r_b, mode_b, tau_b)
            rows1.append({"task": task_name, "model": model_name, "comparison": "FC_extended-LOCAL-COM", "variant_local": "b",
                           **summary_diff(task_name, A_fc, resample2(task_name, lb["test"])), "val_local": key_v(task_name, lb["val"]),
                           "params_local": "CG" + ("+mcw1" if model_name == "xgboost" else ""), **info_b,
                           "note": "same K/router/inference (and tau) as the extended FC; LOCAL-DEV plays the global model; base zones (no overlap)"})
            # (c) own hyperparameter search (one configuration for all local models, chosen on validation)
            best_dev, best_com = None, None
            for p in grid_local(model_name, task_name):
                pdv = local_dev(model_name, task_name, p)
                pcm = local_com(model_name, task_name, p, k_b, pdv, r_b, mode_b, tau_b)
                vd, vc = key_v(task_name, pdv["val"]), key_v(task_name, pcm["val"])
                sel_c.append({"task": task_name, "model": model_name, "params": json.dumps(p), "val_LOCAL-DEV": vd, "val_LOCAL-COM": vc,
                              "test_LOCAL-DEV": metric_err(task_name, errors_of(task_name, "test", pdv["test"])),
                              "test_LOCAL-COM": metric_err(task_name, errors_of(task_name, "test", pcm["test"]))})
                if best_dev is None or best_one(task_name, vd, best_dev[0]):
                    best_dev = (vd, p, pdv)
                if best_com is None or best_one(task_name, vc, best_com[0]):
                    best_com = (vc, p, pcm)
                gc.collect()
            rows1.append({"task": task_name, "model": model_name, "comparison": "FG_extended-LOCAL-DEV", "variant_local": "c",
                           **summary_diff(task_name, A_fg, resample2(task_name, best_dev[2]["test"])), "val_local": best_dev[0],
                           "params_local": json.dumps(best_dev[1])})
            rows1.append({"task": task_name, "model": model_name, "comparison": "FC_extended-LOCAL-COM", "variant_local": "c",
                           **summary_diff(task_name, A_fc, resample2(task_name, best_com[2]["test"])), "val_local": best_com[0],
                           "params_local": json.dumps(best_com[1]), **info_b,
                           "note": "own grid chosen on validation; same K/router/inference as the extended FC"})
            print(f"[1] {model_name}/{task_name} done ({(_t.perf_counter() - t0) / 60:.1f} min)")
    save_sec23(rows1, "bootstrap_extended_local.csv")
    save_sec23(sel_c, "grid_local_validation.csv")
    T_SEC23["analysis1_s"] = _t.perf_counter() - t0

# ---------------------------------------------------------------- 2. section 22 bootstrap with 10000 resamples
if "2" in SEC23_PARTS:
    t0 = _t.perf_counter()
    rows2 = []
    for model_name in MODELS:
        for task_name in TASKS:
            for config_set in ("reference", "extended"):
                M = {e: resample2(task_name, PRED[(model_name, task_name, e, config_set)][1]) for e in STRAT_ORDER}
                comps = [("CC-CG", "CC", "CG"), ("FC-FG", "FC", "FG"), ("FC-CC", "FC", "CC"), ("FG-CG", "FG", "CG")]
                if config_set == "reference":
                    for b in ("LOCAL-COM", "LOCAL-DEV"):
                        M[b] = resample2(task_name, SEC22_BASE[(model_name, task_name, b)]["test"])
                    comps += [("FC-LOCAL-COM", "FC", "LOCAL-COM"), ("FG-LOCAL-DEV", "FG", "LOCAL-DEV")]
                    if model_name == "xgboost":
                        for b in ("LOCAL-COM", "LOCAL-DEV"):
                            M[b + "_mcw1"] = resample2(task_name, XGB_MCW1[(task_name, b)]["test"])
                        comps += [("FC-LOCAL-COM_mcw1", "FC", "LOCAL-COM_mcw1"), ("FG-LOCAL-DEV_mcw1", "FG", "LOCAL-DEV_mcw1")]
                for name, a, b in comps:
                    rows2.append({"task": task_name, "model": model_name, "comparison": name, "config_set": config_set, **summary_diff(task_name, M[a], M[b])})
                scale_f = 1.0 if task_name == "coordinates" else 100.0
                I = ((M["FC"][1] - M["FG"][1]) - (M["CC"][1] - M["CG"][1])) * scale_f
                lo, hi = np.percentile(I, [2.5, 97.5])
                rows2.append({"task": task_name, "model": model_name, "comparison": "I=(FC-FG)-(CC-CG)", "config_set": config_set,
                               "unit": "m" if task_name == "coordinates" else "points FDR",
                               "estimate": ((M["FC"][0] - M["FG"][0]) - (M["CC"][0] - M["CG"][0])) * scale_f,
                               "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0), "p_bootstrap": p_boot(I)})
    save_sec23(rows2, "bootstrap_10000.csv")
    T_SEC23["analysis2_s"] = _t.perf_counter() - t0

# ---------------------------------------------------------------- 3a. federated KNN: real bytes per query
if "3" in SEC23_PARTS:
    t0 = _t.perf_counter()
    rows3a = []
    N_CLI_TRAIN = {c: int((CLIENT_TRAIN == c).sum()) for c in CLIENTS}
    for task_name in TASKS:
        dim = 2 if task_name == "coordinates" else 1
        r_cand = 8 + 8 * dim                                      # distance + target per candidate (as kb_query)
        for config_set in ("reference", "extended"):
            for strat in ("FG", "FC"):
                if config_set == "reference":
                    fam, train_cfg = {"kind": "fusion"}, "base"
                    if strat == "FC":
                        k_z, router, mode, tau, overlap = k_ref("knn", task_name, "FC"), "central", "hard", None, 0.0
                    else:
                        k_z, router, mode, tau, overlap = None, None, None, None, 0.0
                else:
                    b = candidates(ext_sec22, "knn", task_name, strat).iloc[0]
                    fam = b["fam"] if isinstance(b["fam"], dict) else json.loads(b["fam"])
                    train_cfg = str(b["training"])
                    if strat == "FC":
                        k_z, router, mode, tau = int(b["K"]), b["router"], str(b["inference"]).split("@")[0], _tau(b)
                        overlap = float(train_cfg.replace("overlap", "")) if train_cfg.startswith("overlap") else 0.0
                    else:
                        k_z, router, mode, tau, overlap = None, None, None, None, 0.0
                p = dict(BEST_FED[("knn", task_name)]["params"]); p.update(fam.get("params", {}))
                kk = int(p["k"])
                ftype = fam["kind"]
                if ftype == "embedding":
                    q_bytes = int(str(RED_EMBEDDING[task_name].p["hidden"]).split("-")[-1]) * PUB_BYTES_RSSI
                else:
                    q_bytes = len(WAPS) * PUB_BYTES_RSSI

                def n_refs(mask_train):
                    """References held by each client in a zone (prototypes: one per reference position)."""
                    out = {}
                    for c in CLIENTS:
                        m = mask_train & (CLIENT_TRAIN == c)
                        out[c] = int(len(np.unique(POS_TRAIN[m]))) if ftype == "prototypes" else int(m.sum())
                    return out

                def step_down(nr):
                    if ftype == "aggregation":
                        return sum(8 * dim for c, n in nr.items() if n > 0)
                    return sum(min(kk, n) * r_cand for c, n in nr.items() if n > 0)

                n_glob = n_refs(np.ones(len(idx["train"]), dtype=bool))
                nt = len(XS["test"])
                actual_q = (len(CLIENTS) * len(WAPS) * PUB_BYTES_RSSI +
                            (len(CLIENTS) * 8 * dim if ftype == "aggregation" else len(CLIENTS) * kk * r_cand))
                router_q_actual = router_q_real = 0.0
                if strat == "FG":
                    ncli = sum(n > 0 for n in n_glob.values())
                    cli_per_q = np.full(nt, float(ncli))
                    bytes_q = np.full(nt, float(ncli * q_bytes + step_down(n_glob)))
                    zones_per_q = np.zeros(nt)
                else:
                    masks = masks_zone(k_z, overlap)
                    with_model = [m.sum() >= MIN_SAMPLES_CLUSTER for m in masks]
                    n_z = [n_refs(m) for m in masks]
                    P = router_proba(k_z, router)["test"]
                    if mode == "soft":
                        used = [set(np.flatnonzero(P[i] > 0).tolist()) for i in range(nt)]
                    else:
                        am = P.argmax(1)
                        used = [{int(am[i])} for i in range(nt)]
                        if mode == "threshold":
                            low = P.max(1) < tau
                            used = [{-1} if low[i] else u for i, u in enumerate(used)]
                    bytes_q, cli_per_q, zones_per_q = np.zeros(nt), np.zeros(nt), np.zeros(nt)
                    for i, u in enumerate(used):
                        u = {(-1 if (z == -1 or not with_model[z]) else z) for z in u}
                        refs = [n_glob if z == -1 else n_z[z] for z in u]
                        cli = {c for nr in refs for c, n in nr.items() if n > 0}
                        bytes_q[i] = len(cli) * q_bytes + sum(step_down(nr) for nr in refs)
                        cli_per_q[i], zones_per_q[i] = len(cli), len(u)
                    if router == "federated":
                        kr = router_proba(k_z, "federated")["k_router"]
                        router_q_actual = comm_router_knn_query_kb(kr) * 1e3
                        router_q_real = sum(len(WAPS) * PUB_BYTES_RSSI + min(kr, n) * 16 for n in N_CLI_TRAIN.values() if n > 0)
                        bytes_q = bytes_q + router_q_real
                rows3a.append({"block": "knn_query", "task": task_name, "config_set": config_set, "strategy": strat,
                                "family": ftype, "training": train_cfg, "K": k_z, "router": router, "inference": mode, "tau": tau,
                                "k_neighbours": kk, "bytes_query_sent": q_bytes, "n_clients_total": len(CLIENTS),
                                "clients_participants_mean": float(cli_per_q.mean()), "clients_participants_min": float(cli_per_q.min()),
                                "zones_queried_mean": float(zones_per_q.mean()),
                                "KB_query_real_mean": float(bytes_q.mean() / 1e3), "KB_query_real_P95": float(np.percentile(bytes_q, 95) / 1e3),
                                "MB_test_real_total": float(bytes_q.sum() / 1e6),
                                "KB_query_actual": float((actual_q + router_q_actual) / 1e3),
                                "MB_test_actual_total": float(nt * (actual_q + router_q_actual) / 1e6),
                                "KB_router_federated_actual": router_q_actual / 1e3, "KB_router_federated_real": router_q_real / 1e3,
                                "n_test": nt})
    save_sec23(rows3a, "communication_knn_real.csv")
    T_SEC23["analysis3a_s"] = _t.perf_counter() - t0


# ---------------------------------------------------------------- 3b. cyclic XGBoost: real bytes of the booster per visit
class _RecordXGB:
    """Wraps xgb.train: for every client visit it records the bytes of the booster received (before) and returned (after)."""
    def __init__(self, fmt="ubj"):
        self.fmt, self.reg, self._orig = fmt, [], None

    def __enter__(self):
        self._orig = xgb.train
        orig, fmt, reg = self._orig, self.fmt, self.reg

        def wrapper(params, dtrain, num_boost_round=10, *a, **kw):
            prev = kw.get("xgb_model")
            before = len(prev.save_raw(fmt)) if prev is not None else 0
            b = orig(params, dtrain, num_boost_round=num_boost_round, *a, **kw)
            reg.append((before, len(b.save_raw(fmt))))
            return b
        xgb.train = wrapper
        return self

    def __exit__(self, *a):
        xgb.train = self._orig


def bytes_cyclic(reg, n_clients, n_outputs, best_cycle, n_cycles):
    calls_cycle = n_clients * n_outputs
    assert len(reg) == calls_cycle * n_cycles, (len(reg), calls_cycle, n_cycles)
    until = reg[:calls_cycle * int(best_cycle)]
    return (sum(a for a, _ in until), sum(d for _, d in until), sum(a + d for a, d in reg))


def fed_xgb_ref(impl, task_name):
    fam = fam_reference("xgboost", task_name)
    if impl == "XGBCyclicV":
        return factory_fed("xgboost", task_name, fam)
    return create_model_fed("xgboost", task_name, BEST_FED[("xgboost", task_name)]["params"])


if "3" in SEC23_PARTS and "xgboost" in MODELS:
    t0 = _t.perf_counter()
    rows3b = []
    for task_name in TASKS:
        key_name, _ = KEY_SELECTION[task_name]
        n_sal = 2 if task_name == "coordinates" else 1
        g7 = ext_sec22[(ext_sec22["model"] == "xgboost") & (ext_sec22["task"] == task_name) &
                     (ext_sec22["family"] == family_reference("xgboost", task_name)) &
                     (ext_sec22["training"].fillna("global").isin(["base", "global"]))]
        # FG: section 20 implementation (XGBCyclicV, the one behind comm_MB) and the original pipeline one (XGBCyclic)
        for impl in ("XGBCyclicV", "XGBCyclic"):
            with _RecordXGB() as R:
                with seed_model(RANDOM_SEED):
                    m = fed_xgb_ref(impl, task_name)
                    m.fit(data_clients(task_name), XS["val"], Y[task_name]["val"])
            base = m.base if hasattr(m, "base") else m
            n_cli = len(data_clients(task_name))
            mc = base.best_round_
            env, dev_, tot = bytes_cyclic(R.reg, n_cli, n_sal, mc, FED_XGB_CYCLES)
            size_final = sum(len(b.save_raw()) for b in base.boosters_)
            row_g7 = g7[g7["strategy"] == "FG"]
            ref = run_ref("xgboost", task_name, "FG")
            rows3b.append({"block": "xgb_cyclic", "task": task_name, "strategy": "FG", "implementation": impl, "K": None,
                            "n_models": 1, "clients_per_model": n_cli, "cycles": FED_XGB_CYCLES, "best_cycle": mc,
                            "visits_until_best": n_cli * mc, "visits_total": n_cli * FED_XGB_CYCLES,
                            "MB_sent_until_best": env / 1e6, "MB_returned_until_best": dev_ / 1e6,
                            "MB_real_until_best": (env + dev_) / 1e6, "MB_real_all_cycles": tot / 1e6,
                            "MB_actual_formula": n_cli * FED_XGB_CYCLES * size_final / 1e6,
                            "comm_MB_G7": float(row_g7["comm_MB"].iloc[0]) if len(row_g7) else np.nan,
                            "size_ensemble_final_MB": size_final / 1e6,
                            "test_reproduced": metric_err(task_name, errors_of(task_name, "test", m.predict(XS["test"]))),
                            "test_reference_pipeline": ref["test"][key_name],
                            "test_row_section20": float(row_g7[f"test_{key_name}"].iloc[0]) if len(row_g7) else np.nan,
                            "metric": key_name})
            del m
        # FC: reference K, central router, hard routing; one cyclic model per community
        k = k_ref("xgboost", task_name, "FC")
        rt = get_router(k)
        lab = CL_TRUE[k][idx["train"]]
        for impl in ("XGBCyclicV", "XGBCyclic"):
            env_t = dev_t = tot_t = act_t = 0
            mods, n_cl, mcs = {}, [], []
            for cc in range(k):
                sel = lab == cc
                if sel.sum() < MIN_SAMPLES_CLUSTER:
                    continue
                dat = data_clients(task_name, sel)
                vsel = rt["val"] == cc
                with _RecordXGB() as R:
                    with seed_model(RANDOM_SEED):
                        m = fed_xgb_ref(impl, task_name)
                        m.fit(dat, XS["val"][vsel], Y[task_name]["val"][vsel])
                mods[cc] = m
                base = m.base if hasattr(m, "base") else m
                if getattr(base, "boosters_", None) is None:            # single-floor community (constant predictor)
                    continue
                nc_ = len([d for d in dat if len(d[0]) > 0])
                e_, d_, t_ = bytes_cyclic(R.reg, nc_, n_sal, base.best_round_, FED_XGB_CYCLES)
                env_t += e_; dev_t += d_; tot_t += t_
                act_t += nc_ * FED_XGB_CYCLES * sum(len(b.save_raw()) for b in base.boosters_)
                n_cl.append(nc_); mcs.append(base.best_round_)
            glob = model_fg("xgboost", task_name, fam_reference("xgboost", task_name)) if impl == "XGBCyclicV" else get_model_fg("xgboost", task_name)
            pr, _ = predict_per_community(mods, task_name, XS["test"], rt["test"], lambda: glob)
            row_g7 = g7[(g7["strategy"] == "FC") & (g7["K"] == k) & (g7["router"] == "central") & (g7["inference"] == "hard")]
            ref = run_ref("xgboost", task_name, "FC")
            rows3b.append({"block": "xgb_cyclic", "task": task_name, "strategy": "FC", "implementation": impl, "K": k,
                            "n_models": len(n_cl), "clients_per_model": float(np.mean(n_cl)), "cycles": FED_XGB_CYCLES,
                            "best_cycle": float(np.mean(mcs)), "visits_until_best": int(sum(a * b for a, b in zip(n_cl, mcs))),
                            "visits_total": int(sum(n_cl) * FED_XGB_CYCLES),
                            "MB_sent_until_best": env_t / 1e6, "MB_returned_until_best": dev_t / 1e6,
                            "MB_real_until_best": (env_t + dev_t) / 1e6, "MB_real_all_cycles": tot_t / 1e6,
                            "MB_actual_formula": act_t / 1e6,
                            "comm_MB_G7": float(row_g7["comm_MB"].iloc[0]) if len(row_g7) else np.nan,
                            "test_reproduced": metric_err(task_name, errors_of(task_name, "test", pr)),
                            "test_reference_pipeline": ref["test"][key_name],
                            "test_row_section20": float(row_g7[f"test_{key_name}"].iloc[0]) if len(row_g7) else np.nan,
                            "metric": key_name})
            del mods
            gc.collect()
        print(f"[3b] {task_name} done")
    save_sec23(rows3b, "communication_xgb_real.csv")
    T_SEC23["analysis3b_s"] = _t.perf_counter() - t0

# ---------------------------------------------------------------- extras
if "X" in SEC23_PARTS:
    if PUB_DATASET == "TUJI" and os.path.exists(os.path.join(SEC22_DIR, "lodo.csv")):
        lodo = pd.read_csv(os.path.join(SEC22_DIR, "lodo.csv"))
        rows_x = []
        for _, r in lodo.iterrows():
            mte = DEV["test"] == str(r["device_excluded"])
            pr = PRED[(r["model"], r["task"], r["strategy"], "reference")][1]
            rmse_with = metrics_sec22(r["task"], "test", pr[mte], mte)["RMSE"]
            rows_x.append({**r.drop(labels=["dataset"]).to_dict(), "RMSE_with_device": rmse_with,
                            "worsens_m": r["RMSE"] - rmse_with, "worsens_rel_%": 100 * (r["RMSE"] - rmse_with) / rmse_with})
        save_sec23(rows_x, "lodo_per_device.csv")
    if PUB_DATASET == "UJIIndoorLoc":
        rows_u = []
        for k in (3, 4):
            r = json.load(open(os.path.join(dir_runs, name_run("mlp", "floor", "FC", k) + ".json")))
            p = pd.read_csv(os.path.join(dir_pred, name_run("mlp", "floor", "FC", k) + ".csv.gz"))
            p = p[p["SPLIT"] == "test"]
            assert (p["ID"].to_numpy() == IDS["test"]).all()
            lab = CL_TRUE[k][idx["train"]]
            floors_by_client = {c: sorted(map(int, set(Y_FLOOR[idx["train"]][lab == c]))) for c in range(k)}
            floors_cli = {c: {cl: sorted(map(int, set(Y_FLOOR[idx["train"]][(lab == c) & (CLIENT_TRAIN == cl)])))
                             for cl in CLIENTS if ((lab == c) & (CLIENT_TRAIN == cl)).any()} for c in range(k)}
            yt = Y["floor"]["test"]
            err_r = p["cluster_pred"].to_numpy() != p["cluster_oracle"].to_numpy()
            err_p = p["pred_floor"].to_numpy().astype(int) != yt
            rows_u.append({"model": "mlp", "task": "floor", "strategy": "FC", "K": k, "K_selected": K_SEL[("mlp", "floor", "FC")],
                            "val_FDR": r["val"]["FDR"], "test_FDR": r["test"]["FDR"], "n_test": int(len(yt)),
                            "errors_routing_test": int(err_r.sum()), "errors_floor_test": int(err_p.sum()),
                            "errors_floor_with_routing_correct": int((err_p & ~err_r).sum()),
                            "errors_floor_with_routing_wrong": int((err_p & err_r).sum()),
                            "coverage_test": r["test"].get("Coverage"),
                            "floors_per_community": json.dumps({int(c): v for c, v in floors_by_client.items()}),
                            "n_floors_per_community": json.dumps({int(c): len(v) for c, v in floors_by_client.items()}),
                            "floors_per_community_and_client": json.dumps({int(c): v for c, v in floors_cli.items()}),
                            "samples_per_community": json.dumps({int(c): int((lab == c).sum()) for c in range(k)})})
        save_sec23(rows_u, "uji_fc_mlp_floor_K3_K4.csv")

json.dump(T_SEC23, open(os.path.join(SEC23_DIR, "times.json" if T_SEC23 else "times_extra.json"), "w"), indent=2)
print("Section 23 done:", SEC23_PARTS, T_SEC23)
