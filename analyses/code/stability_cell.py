# ============================
# Stability of the improvements over the local baselines on the extra partitions (split seeds 7, 2024, 123, 999)
# ============================
# Runs in an extra-partition notebook after the definitions of sections 20 and 21 (nothing of section 20 is executed).
# The extended configuration selected with seed 42 (same family, training, overlap, router, inference, tau and K)
# is trained here, together with the local baselines (LOCAL-DEV; LOCAL-COM variants b and d, and the variant a
# that matches the reference FC of this partition). Paired bootstrap by test reference position, 10000 resamples, seed 42.
import time as _t
STAB_DIR = os.path.join(dir_results, "sec24_stability")
os.makedirs(STAB_DIR, exist_ok=True)
STAB_B, STAB_SEED_BOOT = 10000, 42
FAMS = json.load(open(os.environ["FAMS_JSON"]))[PUB_DATASET]
STAB_COMBOS = {"TUJI": [("mlp", "coordinates", "FG"), ("mlp", "coordinates", "FC")],
             "UJIIndoorLoc": [("mlp", "coordinates", "FC")]}[PUB_DATASET]
DEV = {s: df[COLUMN_CLIENT].astype(str).to_numpy()[idx[s]] for s in SPLITS}
SPLIT_SEED_STAB = int(os.environ.get("SPLIT_SEED", "42"))

_, INV4 = np.unique(GROUP["test"], return_inverse=True)
G4 = INV4.max() + 1
W4 = np.random.default_rng(STAB_SEED_BOOT).multinomial(G4, np.full(G4, 1 / G4), size=STAB_B).astype(float)
NN4 = W4 @ np.bincount(INV4, minlength=G4).astype(float)


def resample4(task_name, pred):
    e = errors_of(task_name, "test", pred)
    if task_name == "coordinates":
        return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W4 @ np.bincount(INV4, e ** 2, minlength=G4)) / NN4)
    return float(np.mean(e)), (W4 @ np.bincount(INV4, e, minlength=G4)) / NN4


def summary4(task_name, A, B_):
    scale_f = 1.0 if task_name == "coordinates" else 100.0
    d = (A[1] - B_[1]) * scale_f
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"estimate": (A[0] - B_[0]) * scale_f, "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0),
            "p_bootstrap": float(min(1.0, max(1.0 / STAB_B, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))),
            "value_federated": A[0], "value_local": B_[0]}


def local_dev4(model_name, task_name, p):
    loc = {c: create_model(model_name, task_name, p).fit(XS["train"][CLIENT_TRAIN == c], Y[task_name]["train"][CLIENT_TRAIN == c]) for c in CLIENTS}
    out = {}
    for s in ("val", "test"):
        pr = np.zeros((len(XS[s]), 2)) if task_name == "coordinates" else np.zeros(len(XS[s]), dtype=int)
        for c in CLIENTS:
            sel = DEV[s] == c
            if sel.any():
                pr[sel] = loc[c].predict(XS[s][sel])
        out[s] = pr
    return out


def local_com4(model_name, task_name, p, k, pdev, router="central", mode="hard", tau=None, overlap=0.0):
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
        fb = no_model[np.arange(len(P)), P.argmax(1)]
        if mode == "threshold":
            fb = fb | (P.max(1) < tau)
        out[f"pct_fallback_{s}"] = 100 * float((P * no_model).sum(1).mean()) if mode == "soft" else 100 * float(fb.mean())
    out["router_acc_test"] = R["acc_test"]
    return out


t0 = _t.perf_counter()
rows = []
for model_name, task_name, strat in STAB_COMBOS:
    key_name, _ = KEY_SELECTION[task_name]
    cfg = FAMS[f"{model_name}|{task_name}|{strat}"]
    fam = cfg["fam"]
    p_cg = BEST[(model_name, task_name)]["params"]
    base = {"seed_partition": SPLIT_SEED_STAB, "model": model_name, "task": task_name, "metric": key_name}
    pdev = local_dev4(model_name, task_name, p_cg)
    if strat == "FG":
        with seed_model(42):
            FG_CACHE.clear()
            m = model_fg(model_name, task_name, fam)
            pv, pt = m.predict(XS["val"]), m.predict(XS["test"])
        A = resample4(task_name, pt)
        rows.append({**base, "comparison": "FG_ext-LOCAL-DEV", "variant_local": "-", "config": cfg["family"],
                      "val_federated": metric_err(task_name, errors_of(task_name, "val", pv)), "val_local": metric_err(task_name, errors_of(task_name, "val", pdev["val"])),
                      **summary4(task_name, A, resample4(task_name, pdev["test"]))})
        rv, rt = predictions_reference(model_name, task_name, "FG")
        rows.append({**base, "comparison": "FG_ref-LOCAL-DEV", "variant_local": "-", "config": "reference partition",
                      "val_federated": metric_err(task_name, errors_of(task_name, "val", rv)), "val_local": metric_err(task_name, errors_of(task_name, "val", pdev["val"])),
                      **summary4(task_name, resample4(task_name, rt), resample4(task_name, pdev["test"]))})
    else:
        trn = cfg["training"]
        delta = float(trn.replace("overlap", "")) if trn.startswith("overlap") else 0.0
        k, router, mode, tau = int(cfg["K"]), cfg["router"], str(cfg["inference"]).split("@")[0], cfg["tau"]
        with seed_model(42):
            FG_CACHE.clear()
            mods, glob, _, size = train_zones_fed(model_name, task_name, fam, k, delta, trn == "fine_tune")
            pz = predictions_per_zone(mods, glob, task_name)
        R = router_proba(k, router)
        pv = combine(pz["val"], R["val"], task_name, mode, tau)
        pt = combine(pz["test"], R["test"], task_name, mode, tau)
        A = resample4(task_name, pt)
        cdesc = f"{cfg['family']} | {trn} | K={k} {router}/{cfg['inference']}"
        for var, sol in (("b", 0.0), ("d", delta)):
            lc = local_com4(model_name, task_name, p_cg, k, pdev, router, mode, tau, sol)
            rows.append({**base, "comparison": "FC_ext-LOCAL-COM", "variant_local": var, "config": cdesc,
                          "val_federated": metric_err(task_name, errors_of(task_name, "val", pv)), "val_local": metric_err(task_name, errors_of(task_name, "val", lc["val"])),
                          "pct_fallback_test_local": lc["pct_fallback_test"], "router_acc_test": lc["router_acc_test"],
                          **summary4(task_name, A, resample4(task_name, lc["test"]))})
        # reference FC of this partition (K chosen on validation here) against LOCAL-COM a (same K, central hard)
        k_r = K_SEL.get((model_name, task_name, "FC"))
        rv, rt = predictions_reference(model_name, task_name, "FC")
        loc_res = local_com4(model_name, task_name, p_cg, k_r, pdev, "central", "hard", None, 0.0)
        rows.append({**base, "comparison": "FC_ref-LOCAL-COM", "variant_local": "a", "config": f"reference partition K={k_r}",
                      "val_federated": metric_err(task_name, errors_of(task_name, "val", rv)), "val_local": metric_err(task_name, errors_of(task_name, "val", loc_res["val"])),
                      "pct_fallback_test_local": loc_res["pct_fallback_test"], "router_acc_test": loc_res["router_acc_test"],
                      **summary4(task_name, resample4(task_name, rt), resample4(task_name, loc_res["test"]))})
    print(f"[stability] {PUB_DATASET} s{SPLIT_SEED_STAB} {model_name}/{task_name}/{strat} done ({(_t.perf_counter() - t0) / 60:.1f} min)", flush=True)
t = pd.DataFrame(rows)
t.insert(0, "dataset", PUB_DATASET)
t["t_total_s"] = _t.perf_counter() - t0
t.to_csv(os.path.join(STAB_DIR, "stability_local.csv"), index=False)
t.to_csv("stability_local.csv", index=False)
print(t.to_string())
