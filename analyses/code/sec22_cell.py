# ============================
# 22. ADDITIONAL ANALYSES
# ============================
# Runs after sections 1-21 with REUSE_RESULTS = True: reference models, predictions and
# section 20/21 results come from the cache of the final run. Selection uses validation only.
import math
from sklearn.ensemble import ExtraTreesRegressor

SEC22_PARTS = os.environ.get("SEC22_PARTS", "G,F,B,A,D1,C,E").split(",")
SEC22_DIR = os.path.join(dir_results, "sec22")
os.makedirs(SEC22_DIR, exist_ok=True)
SEC22_B = 2000
SEC22_SEED_BOOT = 42
DEV = {s: df[COLUMN_CLIENT].astype(str).to_numpy()[idx[s]] for s in SPLITS}


def save_sec22(table, name):
    table = pd.DataFrame(table)
    table.insert(0, "dataset", PUB_DATASET)
    table.to_csv(os.path.join(SEC22_DIR, name), index=False)
    print(f"{name}: {len(table)} rows")
    return table


def metrics_sec22(task_name, s, pred, mask=None):
    yt = Y[task_name][s] if mask is None else Y[task_name][s][mask]
    if task_name == "coordinates":
        e = np.linalg.norm(yt - pred, axis=1)
        return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "ME": float(e.mean()), "P90": float(np.percentile(e, 90)), "FDR": np.nan}
    return {"RMSE": np.nan, "ME": np.nan, "P90": np.nan, "FDR": float(np.mean(yt == np.asarray(pred).astype(int)))}


def k_ref(model_name, task_name, strat):
    return K_SEL.get((model_name, task_name, strat)) if strat in ("CC", "FC") else None


def run_ref(model_name, task_name, strat):
    return json.load(open(os.path.join(dir_runs, name_run(model_name, task_name, strat, k_ref(model_name, task_name, strat)) + ".json")))


ext_sec22 = table_extended()
ext_sec22 = ext_sec22[ext_sec22["seed"] == RANDOM_SEED].reset_index(drop=True)
PRED = {}      # (model, task, strategy, config_set) -> (pred_val, pred_test)
for model_name in MODELS:
    for task_name in TASKS:
        for strat in STRAT_ORDER:
            PRED[(model_name, task_name, strat, "reference")] = predictions_reference(model_name, task_name, strat)
            if strat == "CG":
                PRED[(model_name, task_name, strat, "extended")] = PRED[(model_name, task_name, strat, "reference")]
            else:
                PRED[(model_name, task_name, strat, "extended")] = predict_row(candidates(ext_sec22, model_name, task_name, strat).iloc[0])

# ---------------------------------------------------------------- G. checks
if "G" in SEC22_PARTS:
    pub_est_sec22 = pd.read_csv(os.path.join(dir_pub, "statistics_per_combination.csv"))
    g = []
    for model_name in MODELS:
        for task_name in TASKS:
            for strat in STRAT_ORDER:
                r = run_ref(model_name, task_name, strat)
                k = k_ref(model_name, task_name, strat)
                f = {"model": model_name, "task": task_name, "strategy": strat, "K": k}
                for c in ("RMSE", "ME", "Median", "P90", "P95", "FDR"):
                    if c in r["test"]:
                        f[f"test_{c}"] = r["test"][c]
                for c in ("RMSE", "FDR"):
                    if c in r["val"]:
                        f[f"val_{c}"] = r["val"][c]
                fe = pub_est_sec22[(pub_est_sec22["model"] == model_name) & (pub_est_sec22["task"] == task_name) & (pub_est_sec22["strategy"] == strat)]
                if len(fe):
                    f["tableVI_test_ref"] = float(fe["test_ref"].iloc[0])
                    f["tableVI_test_selected"] = float(fe["test_selected"].iloc[0])
                    f["tableVI_improvement_rel_%"] = float(fe["improvement_rel_%"].iloc[0])
                if strat in ("CC", "FC"):
                    # share of queries answered by the global fallback, and clients per community
                    f["pct_test_fallback_global"] = 100 * (1 - r["test"]["Coverage"])
                    f["pct_val_fallback_global"] = 100 * (1 - r["val"]["Coverage"])
                    lab = CL_TRUE[k][idx["train"]]
                    with_model = [c for c in range(k) if (lab == c).sum() >= MIN_SAMPLES_CLUSTER]
                    n_cli = [len(set(CLIENT_TRAIN[lab == c])) for c in with_model]
                    f["communities_with_model"] = len(with_model)
                    f["communities_without_model"] = int(k - len(with_model))
                    f["clients_per_community_mean"] = float(np.mean(n_cli))
                    f["clients_per_community_min"] = int(np.min(n_cli))
                    f["n_clients_total"] = len(CLIENTS)
                    f["best_round_mean"] = r.get("best_round")
                elif strat == "FG":
                    f["best_round"] = r.get("best_round")
                g.append(f)
    save_sec22(g, "checks_G.csv")

    # G3: FC with federated routers versus the central router (same candidate pool)
    pub_fc_sec22 = pd.read_csv(os.path.join(dir_pub, "fc_router_federated.csv"))
    g3 = []
    for (model_name, task_name), s3 in pub_fc_sec22.groupby(["model", "task"]):
        key_name, opt_direction = KEY_SELECTION[task_name]
        sign = 1 if opt_direction == "minimize" else -1
        c = s3[s3["variant"] == "central router only"].iloc[0]
        for _, r in s3.iterrows():
            g3.append({"model": model_name, "task": task_name, "variant": r["variant"], "config": r["config"], "router": r["router"],
                       "inference": r["inference"], "router_acc_test": r["router_acc_test"],
                       "val": r[f"val_{key_name}"], "test": r[f"test_{key_name}"],
                       "test_router_central": c[f"test_{key_name}"], "config_router_central": c["config"],
                       "inference_router_central": c["inference"],
                       "change_vs_central": r[f"test_{key_name}"] - c[f"test_{key_name}"],
                       "change_rel_vs_central_%": 100 * (r[f"test_{key_name}"] - c[f"test_{key_name}"]) / c[f"test_{key_name}"],
                       "worse_than_central": bool(sign * (r[f"test_{key_name}"] - c[f"test_{key_name}"]) > 0)})
    save_sec22(g3, "routers_comparison.csv")

    # G7: size of the XGBoost ensembles that are sent (full ensemble per visit) and visits, FG vs FC reference
    g7 = []
    for task_name in TASKS:
        for strat in ("FG", "FC"):
            row = ext_sec22[(ext_sec22["model"] == "xgboost") & (ext_sec22["task"] == task_name) & (ext_sec22["strategy"] == strat) &
                           (ext_sec22["family"] == family_reference("xgboost", task_name)) &
                           (ext_sec22["training"].fillna("global").isin(["base", "global"]))]
            if strat == "FC":
                row = row[(row["K"] == k_ref("xgboost", task_name, "FC")) & (row["router"] == "central") & (row["inference"] == "hard")]
            if len(row):
                row = row.iloc[0]
                g7.append({"task": task_name, "strategy": strat, "K": row.get("K"), "comm_MB": row.get("comm_MB"),
                           "best_round": row.get("best_round"), "n_models": row.get("n_models")})
    save_sec22(g7, "communication_xgb_G7.csv")

# ---------------------------------------------------------------- F. selected extended configurations
if "F" in SEC22_PARTS:
    rows_f = []
    for model_name in MODELS:
        for task_name in TASKS:
            key_name, _ = KEY_SELECTION[task_name]
            for strat in ("FG", "CC", "FC"):
                cand = candidates(ext_sec22, model_name, task_name, strat)
                if cand.empty:
                    continue
                chosen = [("selected", cand.iloc[0])]
                if strat == "FC":
                    cc = cand[cand["router"] == "central"]
                    if len(cc):
                        chosen.append(("selected_only_router_central", cc.iloc[0]))
                    fd = cand[cand["router"] != "central"]
                    if len(fd):
                        chosen.append(("selected_only_router_federated", fd.iloc[0]))
                for origin, b in chosen:
                    fam = b.get("fam") if isinstance(b.get("fam"), dict) else {}
                    trn = str(b.get("training"))
                    rows_f.append({"model": model_name, "task": task_name, "strategy": strat, "origin": origin,
                                    "family": b["family"], "group": b.get("group"), "fam_json": json.dumps(fam, default=str),
                                    "training": trn, "overlap": float(trn.replace("overlap", "")) if trn.startswith("overlap") else 0.0,
                                    "fine_tune": trn == "fine_tune", "hp_own": trn == "hp_own",
                                    "router": b.get("router"), "inference": b.get("inference"), "tau": b.get("tau"),
                                    "K": b.get("K"), "metric": key_name, "val": b[f"val_{key_name}"], "test": b[f"test_{key_name}"],
                                    "router_acc_test": b.get("router_acc_test"), "comm_MB": b.get("comm_MB"),
                                    "n_configs": len(cand)})
    save_sec22(rows_f, "extended_selection.csv")

# ---------------------------------------------------------------- B. baselines
SEC22_BASE = {}
if "B" in SEC22_PARTS:
    rows_b = []
    for task_name in TASKS:
        # B4: global Extra Trees with the router settings
        kw = {c: v for c, v in ROUTER_PARAMS.items() if c != "class_weight"}
        m = (ExtraTreesRegressor(**kw) if task_name == "coordinates" else ExtraTreesClassifier(**ROUTER_PARAMS)).fit(XS["train"], Y[task_name]["train"])
        for s in ("val", "test"):
            rows_b.append({"baseline": "B4_ExtraTrees_global", "model": "extratrees", "task": task_name, "K": None, "split": s,
                            **metrics_sec22(task_name, s, m.predict(XS[s]))})
        del m
        # B3: centroid (or majority floor) of the community chosen by the router
        for k in K_LIST:
            rt = get_router(k)
            lab = CL_TRUE[k][idx["train"]]
            if task_name == "coordinates":
                table_c = np.array([Y_COORD[idx["train"]][lab == c].mean(axis=0) for c in range(k)])
            else:
                table_c = np.array([pd.Series(Y_FLOOR[idx["train"]][lab == c]).mode().iloc[0] for c in range(k)])
            for s in ("val", "test"):
                rows_b.append({"baseline": "B3_centroid_community", "model": "router", "task": task_name, "K": k, "split": s,
                                "K_selection_val": False, **metrics_sec22(task_name, s, table_c[rt[s]])})
        for model_name in MODELS:
            p = BEST[(model_name, task_name)]["params"]
            # B1: LOCAL-DEV, one model per device with the CG hyperparameters
            loc = {c: create_model(model_name, task_name, p).fit(XS["train"][CLIENT_TRAIN == c], Y[task_name]["train"][CLIENT_TRAIN == c]) for c in CLIENTS}
            pred_dev = {}
            for s in ("val", "test"):
                pr = np.zeros((len(XS[s]), 2)) if task_name == "coordinates" else np.zeros(len(XS[s]), dtype=int)
                sin_model = ~np.isin(DEV[s], CLIENTS)
                for c in CLIENTS:
                    sel = DEV[s] == c
                    if sel.any():
                        pr[sel] = loc[c].predict(XS[s][sel])
                pred_dev[s] = pr
                rows_b.append({"baseline": "B1_LOCAL_DEV", "model": model_name, "task": task_name, "K": None, "split": s,
                                "queries_without_model_device": int(sin_model.sum()), **metrics_sec22(task_name, s, pr)})
            SEC22_BASE[(model_name, task_name, "LOCAL-DEV")] = pred_dev
            del loc
            # B2: LOCAL-COM, same router and K as FC; one model per (community, device); LOCAL-DEV when < 10 fingerprints
            k = k_ref(model_name, task_name, "FC")
            rt = get_router(k)
            lab = CL_TRUE[k][idx["train"]]
            models_cd = {}
            for cc in range(k):
                for c in CLIENTS:
                    sel = (lab == cc) & (CLIENT_TRAIN == c)
                    if sel.sum() >= MIN_SAMPLES_CLUSTER:
                        models_cd[(cc, c)] = create_model(model_name, task_name, p).fit(XS["train"][sel], Y[task_name]["train"][sel])
            pred_com = {}
            for s in ("val", "test"):
                pr = np.array(pred_dev[s], copy=True)
                uses = np.zeros(len(pr), dtype=bool)
                for (cc, c), mm in models_cd.items():
                    sel = (rt[s] == cc) & (DEV[s] == c)
                    if sel.any():
                        pr[sel] = mm.predict(XS[s][sel])
                        uses[sel] = True
                pred_com[s] = pr
                rows_b.append({"baseline": "B2_LOCAL_COM", "model": model_name, "task": task_name, "K": k, "split": s,
                                "pct_queries_model_community_device": 100 * uses.mean(),
                                "n_models_community_device": len(models_cd), **metrics_sec22(task_name, s, pr)})
            SEC22_BASE[(model_name, task_name, "LOCAL-COM")] = pred_com
            del models_cd
            gc.collect()
            print(f"[B] {model_name}/{task_name} done")
    save_sec22(rows_b, "baselines.csv")
    joblib.dump(SEC22_BASE, os.path.join(SEC22_DIR, "baselines_pred.joblib"), compress=3)

# ---------------------------------------------------------------- A. paired bootstrap between strategies
if "A" in SEC22_PARTS:
    if not SEC22_BASE and os.path.exists(os.path.join(SEC22_DIR, "baselines_pred.joblib")):
        SEC22_BASE = joblib.load(os.path.join(SEC22_DIR, "baselines_pred.joblib"))
    _, inv = np.unique(GROUP["test"], return_inverse=True)
    G_n = inv.max() + 1
    n_g = np.bincount(inv, minlength=G_n).astype(float)
    W = np.random.default_rng(SEC22_SEED_BOOT).multinomial(G_n, np.full(G_n, 1 / G_n), size=SEC22_B).astype(float)
    nn_w = W @ n_g

    def resample(task_name, pred):
        """Point metric on test and its value in each bootstrap resample (resampling reference positions)."""
        e = errors_of(task_name, "test", pred)
        if task_name == "coordinates":
            return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W @ np.bincount(inv, e ** 2, minlength=G_n)) / nn_w)
        return float(np.mean(e)), (W @ np.bincount(inv, e, minlength=G_n)) / nn_w

    rows_a = []
    for model_name in MODELS:
        for task_name in TASKS:
            scale = 1.0 if task_name == "coordinates" else 100.0          # floor: percentage points of FDR
            for config_set in ("reference", "extended"):
                M = {e: resample(task_name, PRED[(model_name, task_name, e, config_set)][1]) for e in STRAT_ORDER}
                comps = [("CC-CG", "CC", "CG"), ("FC-FG", "FC", "FG"), ("FC-CC", "FC", "CC"), ("FG-CG", "FG", "CG")]
                if config_set == "reference":
                    for b in ("LOCAL-COM", "LOCAL-DEV"):
                        if (model_name, task_name, b) in SEC22_BASE:
                            M[b] = resample(task_name, SEC22_BASE[(model_name, task_name, b)]["test"])
                    comps += [("FC-LOCAL-COM", "FC", "LOCAL-COM"), ("FG-LOCAL-DEV", "FG", "LOCAL-DEV")]
                for name, a, b in comps:
                    if a not in M or b not in M:
                        continue
                    d = (M[a][1] - M[b][1]) * scale
                    rel = 100 * (M[a][1] - M[b][1]) / M[b][1]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    rlo, rhi = np.percentile(rel, [2.5, 97.5])
                    rows_a.append({"task": task_name, "model": model_name, "comparison": name, "config_set": config_set,
                                    "unit": "m" if task_name == "coordinates" else "points FDR",
                                    "estimate": (M[a][0] - M[b][0]) * scale, "ci_low": lo, "ci_high": hi,
                                    "excludes_zero": bool(lo > 0 or hi < 0),
                                    "estimate_rel_%": 100 * (M[a][0] - M[b][0]) / M[b][0], "ci_rel_low_%": rlo, "ci_rel_high_%": rhi,
                                    "value_a": M[a][0], "value_b": M[b][0]})
                I = ((M["FC"][1] - M["FG"][1]) - (M["CC"][1] - M["CG"][1])) * scale
                lo, hi = np.percentile(I, [2.5, 97.5])
                rows_a.append({"task": task_name, "model": model_name, "comparison": "I=(FC-FG)-(CC-CG)", "config_set": config_set,
                                "unit": "m" if task_name == "coordinates" else "points FDR",
                                "estimate": ((M["FC"][0] - M["FG"][0]) - (M["CC"][0] - M["CG"][0])) * scale,
                                "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0)})
    save_sec22(rows_a, "bootstrap_strategies.csv")

# ---------------------------------------------------------------- D1. CG with extra model seeds
if "D1" in SEC22_PARTS:
    rows_d1 = []
    for model_name in MODELS:
        for task_name in TASKS:
            for s_ in [RANDOM_SEED] + list(EXT_SEEDS_EXTRA):
                if model_name == "knn" and s_ != RANDOM_SEED:
                    continue                                          # KNN is deterministic
                with seed_model(s_):
                    m = create_model(model_name, task_name, BEST[(model_name, task_name)]["params"]).fit(XS["train"], Y[task_name]["train"])
                    for s in ("val", "test"):
                        rows_d1.append({"model": model_name, "task": task_name, "strategy": "CG", "seed": s_, "split": s,
                                         **metrics_sec22(task_name, s, m.predict(XS[s]))})
                del m
    save_sec22(rows_d1, "cg_seeds.csv")

# ---------------------------------------------------------------- C. FG with matched capacity
if "C" in SEC22_PARTS:
    rows_c, curves = [], []
    n_cli = len(CLIENTS)
    _cycles_ref, _rounds_ref = FED_XGB_CYCLES, FED_MLP_ROUNDS
    for task_name in TASKS:
        key_name, _ = KEY_SELECTION[task_name]
        # XGBoost: cycles so that the trees per output reach the CG count (best cycle still chosen on validation)
        pf = dict(BEST_FED[("xgboost", task_name)]["params"])
        lr = int(pf.get("local_rounds", 1))
        n_cg = int(BEST[("xgboost", task_name)]["params"]["n_estimators"])
        cycles = int(math.ceil(n_cg / (n_cli * lr)))
        FED_XGB_CYCLES = cycles
        t0 = time.perf_counter()
        m = create_model_fed("xgboost", task_name, pf).fit(data_clients(task_name), XS["val"], Y[task_name]["val"])
        FED_XGB_CYCLES = _cycles_ref
        ref = run_ref("xgboost", task_name, "FG")
        rows_c.append({"model": "xgboost", "task": task_name, "config": f"cyclic cycles={cycles} local_rounds={lr}",
                        "rounds_or_cycles": cycles, "trees_per_output_max": cycles * n_cli * lr, "trees_CG": n_cg,
                        "best_cycle": m.best_round_, "t_fit_s": time.perf_counter() - t0,
                        **{f"val_{c}": v for c, v in metrics_sec22(task_name, "val", m.predict(XS["val"])).items()},
                        **{f"test_{c}": v for c, v in metrics_sec22(task_name, "test", m.predict(XS["test"])).items()},
                        "val_FG_ref": ref["val"][key_name], "test_FG_ref": ref["test"][key_name],
                        "cycles_ref": _cycles_ref, "trees_per_output_ref": _cycles_ref * n_cli * lr, "best_cycle_ref": ref.get("best_round")})
        del m
        # validation curves per cycle and per client visit (SOD and UJI)
        if PUB_DATASET in ("SODIndoorLoc", "UJIIndoorLoc"):
            aux = XGBCyclic(task_name, pf)
            cl = data_clients(task_name)
            le = LabelEncoder().fit(np.concatenate([y for _, y in cl])) if task_name == "floor" else None
            codes = (lambda y: y) if task_name == "coordinates" else (lambda y: le.transform(y))
            outputs = [("reg:squarederror", None)] * 2 if task_name == "coordinates" else [("multi:softprob", len(le.classes_))]
            dv, dt = xgb.DMatrix(XS["val"]), xgb.DMatrix(XS["test"])
            yv, yt = codes(Y[task_name]["val"]), codes(Y[task_name]["test"])
            for y_label, nc in (("reference", _cycles_ref), ("capacity_matched", cycles)):
                rng = np.random.default_rng(RANDOM_SEED)                  # same order as XGBCyclic
                bst = [None] * len(outputs)
                visit = 0
                for cycle in range(nc):
                    for c in rng.permutation(len(cl)):
                        Xc, yc = cl[c][0], codes(cl[c][1])
                        for j, (obj, ncl) in enumerate(outputs):
                            et = yc[:, j] if task_name == "coordinates" else yc
                            bst[j] = xgb.train(aux._params(obj, ncl), xgb.DMatrix(Xc, label=et), num_boost_round=lr, xgb_model=bst[j])
                        visit += 1
                        pred = lambda dm: np.column_stack([b.predict(dm) for b in bst]) if task_name == "coordinates" else bst[0].predict(dm).argmax(1)
                        cfg = json.loads(bst[0].save_config())["learner"]["learner_model_param"]
                        curves.append({"task": task_name, "curve": y_label, "cycle": cycle + 1, "visit": visit,
                                       "client": CLIENTS[c] if len(cl) == n_cli else int(c),
                                       "val_loss": loss_val(task_name, yv, pred(dv)), "test_loss": loss_val(task_name, yt, pred(dt)),
                                       "loss_client_visited": loss_val(task_name, yc, pred(xgb.DMatrix(Xc))),
                                       "trees_per_output": bst[0].num_boosted_rounds(), "base_score_output0": cfg.get("base_score"),
                                       "base_score_output1": json.loads(bst[1].save_config())["learner"]["learner_model_param"].get("base_score") if len(bst) > 1 else None})
            del aux
        # MLP: 120 FedAvg rounds instead of 40
        FED_MLP_ROUNDS = 120
        t0 = time.perf_counter()
        m = create_model_fed("mlp", task_name, BEST_FED[("mlp", task_name)]["params"]).fit(data_clients(task_name), XS["val"], Y[task_name]["val"])
        FED_MLP_ROUNDS = _rounds_ref
        ref = run_ref("mlp", task_name, "FG")
        rows_c.append({"model": "mlp", "task": task_name, "config": "FedAvg rounds=120", "rounds_or_cycles": 120,
                        "best_cycle": m.best_round_, "t_fit_s": time.perf_counter() - t0,
                        **{f"val_{c}": v for c, v in metrics_sec22(task_name, "val", m.predict(XS["val"])).items()},
                        **{f"test_{c}": v for c, v in metrics_sec22(task_name, "test", m.predict(XS["test"])).items()},
                        "val_FG_ref": ref["val"][key_name], "test_FG_ref": ref["test"][key_name],
                        "cycles_ref": _rounds_ref, "best_cycle_ref": ref.get("best_round")})
        del m
        gc.collect()
        print(f"[C] {task_name} done")
    save_sec22(rows_c, "fg_capacity.csv")
    if curves:
        save_sec22(curves, "curves_fg_xgb.csv")

# ---------------------------------------------------------------- E. leave one device out
if "E" in SEC22_PARTS and PUB_DATASET in ("TUJI", "TUT"):
    rows_e = []
    task_name = "coordinates"
    for d in CLIENTS:
        mtr, mva, mte = CLIENT_TRAIN != d, DEV["val"] != d, DEV["test"] == d
        Xtr, ytr, cli_tr = XS["train"][mtr], Y[task_name]["train"][mtr], CLIENT_TRAIN[mtr]
        Xva, yva = XS["val"][mva], Y[task_name]["val"][mva]
        Xte = XS["test"][mte]
        others = [c for c in CLIENTS if c != d]
        for model_name in MODELS:
            p, pf = BEST[(model_name, task_name)]["params"], BEST_FED[(model_name, task_name)]["params"]
            cg = create_model(model_name, task_name, p).fit(Xtr, ytr)
            fg = create_model_fed(model_name, task_name, pf).fit([(Xtr[cli_tr == c], ytr[cli_tr == c]) for c in others], Xva, yva)
            res = {"CG": (cg.predict(Xte), None), "FG": (fg.predict(Xte), None)}
            for strat in ("CC", "FC"):
                k = k_ref(model_name, task_name, strat)
                lab = CL_TRUE[k][idx["train"]][mtr]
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
                res[strat] = (pr, float(np.mean(rte == CL_TRUE[k][idx["test"]][mte])), float(cub.mean()))
                del router, mods
            for strat, v in res.items():
                rows_e.append({"device_excluded": d, "model": model_name, "task": task_name, "strategy": strat,
                                "K": k_ref(model_name, task_name, strat), "n_test": int(mte.sum()),
                                "router_acc_test": v[1] if len(v) > 2 else None, "coverage_test": v[2] if len(v) > 2 else None,
                                **metrics_sec22(task_name, "test", v[0], mte)})
            del cg, fg
            gc.collect()
            print(f"[E] {d} {model_name} done")
    save_sec22(rows_e, "lodo.csv")

print("Section 22 done:", SEC22_PARTS, "->", SEC22_DIR)
