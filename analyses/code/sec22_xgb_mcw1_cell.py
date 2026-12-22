# B1/B2 with XGBoost and min_child_weight = 1 (the CG value is tuned on the full train set and blocks splits on small local sets)
rows_v, base_v = [], {}
for task_name in TASKS:
    p = dict(BEST[("xgboost", task_name)]["params"], min_child_weight=1)
    loc = {c: create_model("xgboost", task_name, p).fit(XS["train"][CLIENT_TRAIN == c], Y[task_name]["train"][CLIENT_TRAIN == c]) for c in CLIENTS}
    k = k_ref("xgboost", task_name, "FC"); rt = get_router(k); lab = CL_TRUE[k][idx["train"]]
    mcd = {}
    for cc in range(k):
        for c in CLIENTS:
            sel = (lab == cc) & (CLIENT_TRAIN == c)
            if sel.sum() >= MIN_SAMPLES_CLUSTER:
                mcd[(cc, c)] = create_model("xgboost", task_name, p).fit(XS["train"][sel], Y[task_name]["train"][sel])
    for s in ("val", "test"):
        pr = np.zeros((len(XS[s]), 2)) if task_name == "coordinates" else np.zeros(len(XS[s]), dtype=int)
        for c in CLIENTS:
            sel = DEV[s] == c
            if sel.any():
                pr[sel] = loc[c].predict(XS[s][sel])
        rows_v.append({"baseline": "B1_LOCAL_DEV_mcw1", "model": "xgboost", "task": task_name, "K": None, "split": s, **metrics_sec22(task_name, s, pr)})
        prc = np.array(pr, copy=True)
        for (cc, c), mm in mcd.items():
            sel = (rt[s] == cc) & (DEV[s] == c)
            if sel.any():
                prc[sel] = mm.predict(XS[s][sel])
        rows_v.append({"baseline": "B2_LOCAL_COM_mcw1", "model": "xgboost", "task": task_name, "K": k, "split": s, **metrics_sec22(task_name, s, prc)})
        if s == "test":
            base_v[(task_name, "LOCAL-DEV")], base_v[(task_name, "LOCAL-COM")] = pr, prc
save_sec22(rows_v, "baselines_xgb_mcw1.csv")
# bootstrap FC-LOCAL-COM and FG-LOCAL-DEV with these baselines (same resamples as block A)
_, inv = np.unique(GROUP["test"], return_inverse=True)
G_n = inv.max() + 1
W = np.random.default_rng(SEC22_SEED_BOOT).multinomial(G_n, np.full(G_n, 1 / G_n), size=SEC22_B).astype(float)
nn_w = W @ np.bincount(inv, minlength=G_n).astype(float)
def resample(task_name, pred):
    e = errors_of(task_name, "test", pred)
    if task_name == "coordinates":
        return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W @ np.bincount(inv, e ** 2, minlength=G_n)) / nn_w)
    return float(np.mean(e)), (W @ np.bincount(inv, e, minlength=G_n)) / nn_w
fa = []
for task_name in TASKS:
    scale_f = 1.0 if task_name == "coordinates" else 100.0
    for name, strat, b in (("FC-LOCAL-COM_mcw1", "FC", "LOCAL-COM"), ("FG-LOCAL-DEV_mcw1", "FG", "LOCAL-DEV")):
        A_, B_ = resample(task_name, PRED[("xgboost", task_name, strat, "reference")][1]), resample(task_name, base_v[(task_name, b)])
        d = (A_[1] - B_[1]) * scale_f
        lo, hi = np.percentile(d, [2.5, 97.5])
        fa.append({"task": task_name, "model": "xgboost", "comparison": name, "config_set": "reference",
                   "unit": "m" if task_name == "coordinates" else "points FDR", "estimate": (A_[0] - B_[0]) * scale_f,
                   "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0), "value_a": A_[0], "value_b": B_[0]})
save_sec22(fa, "bootstrap_baselines_xgb_mcw1.csv")
