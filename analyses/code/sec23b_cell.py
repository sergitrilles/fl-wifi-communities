# ============================
# 23b. SECTION 23b: extended configuration (Table S6, chosen on validation) versus the reference of the SAME strategy
# ============================
# Runs after the section 22 setup cell (PRED). Paired bootstrap by test reference position, 10000 resamples, seed 42.
SEC23_DIR = os.path.join(dir_results, "sec23")
os.makedirs(SEC23_DIR, exist_ok=True)
SEC23_B = 10000
_, INV2 = np.unique(GROUP["test"], return_inverse=True)
G2 = INV2.max() + 1
W2 = np.random.default_rng(SEC22_SEED_BOOT).multinomial(G2, np.full(G2, 1 / G2), size=SEC23_B).astype(float)
NN2 = W2 @ np.bincount(INV2, minlength=G2).astype(float)


def resample2(task_name, pred):
    e = errors_of(task_name, "test", pred)
    if task_name == "coordinates":
        return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W2 @ np.bincount(INV2, e ** 2, minlength=G2)) / NN2)
    return float(np.mean(e)), (W2 @ np.bincount(INV2, e, minlength=G2)) / NN2


pub_est2 = pd.read_csv(os.path.join(dir_pub, "statistics_per_combination.csv"))
rows = []
for model_name in MODELS:
    for task_name in TASKS:
        scale_f = 1.0 if task_name == "coordinates" else 100.0
        for strat in ("FG", "CC", "FC"):
            A = resample2(task_name, PRED[(model_name, task_name, strat, "extended")][1])
            R = resample2(task_name, PRED[(model_name, task_name, strat, "reference")][1])
            d = (A[1] - R[1]) * scale_f
            lo, hi = np.percentile(d, [2.5, 97.5])
            pe = pub_est2[(pub_est2["model"] == model_name) & (pub_est2["task"] == task_name) & (pub_est2["strategy"] == strat)]
            rows.append({"task": task_name, "model": model_name, "strategy": strat, "comparison": f"{strat}_ext-{strat}_ref",
                          "unit": "m" if task_name == "coordinates" else "points FDR",
                          "estimate": (A[0] - R[0]) * scale_f, "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0),
                          "p_bootstrap": float(min(1.0, max(1.0 / SEC23_B, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))),
                          "value_extended": A[0], "value_reference": R[0],
                          "estimate_pub2000": float(pe["diff_test"].iloc[0]) * scale_f if len(pe) else np.nan,
                          "ci_low_pub2000": float(pe["CI95_low"].iloc[0]) * scale_f if len(pe) else np.nan,
                          "ci_high_pub2000": float(pe["CI95_high"].iloc[0]) * scale_f if len(pe) else np.nan,
                          "p_bootstrap_pub2000": float(pe["p_bootstrap"].iloc[0]) if len(pe) else np.nan,
                          "config_selected": pe["config_selected"].iloc[0] if len(pe) else None})
t = pd.DataFrame(rows)
t.insert(0, "dataset", PUB_DATASET)
t.to_csv(os.path.join(SEC23_DIR, "bootstrap_extended_vs_reference.csv"), index=False)
print(t[["model", "task", "strategy", "estimate", "estimate_pub2000", "ci_low", "ci_high", "p_bootstrap"]].to_string())
