"""Section 23b: Holm for extended-vs-reference (same strategy) and counts behind specific sentences of the paper.
Usage: python combine_sec23b.py <folder with sec23/ and sec24/>
Expects in sec23/: per_dataset/*/bootstrap_extended_vs_reference.csv, and bootstrap_10000.csv and
bootstrap_extended_local.csv already joined by combine_sec23.py. In sec24/: bootstrap_local_d_e.csv, from
combine_sec24.py. LOCAL-COM is variant (d): same K, router, inference, threshold and overlap as the extended FC."""
import sys, os, glob
import numpy as np
import pandas as pd

d = os.path.join(sys.argv[1], "sec23")
d3 = os.path.join(sys.argv[1], "sec24")
ALPHA = 0.05


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def in_favour(df):
    """True when the first term is better: lower RMSE (coordinates) or higher FDR (floor)."""
    return np.where(df["task"] == "coordinates", df["estimate"] < 0, df["estimate"] > 0)


# ---------------- 1. extended versus reference of the same strategy
fs = sorted(glob.glob(os.path.join(d, "per_dataset", "*", "bootstrap_extended_vs_reference.csv")))
av = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
av["diff_vs_pub2000"] = av["estimate"] - av["estimate_pub2000"]
av["matches_pub2000"] = np.isclose(av["estimate"], av["estimate_pub2000"], atol=1e-9)
av["sig_nominal"] = av["p_bootstrap"] < ALPHA
av["sig_nominal_pub2000"] = av["p_bootstrap_pub2000"] < ALPHA
av["ci_excludes_zero_pub2000"] = (av["ci_low_pub2000"] > 0) | (av["ci_high_pub2000"] < 0)
av["in_favour_extended"] = in_favour(av)
av["p_holm_per_strategy"] = av.groupby(["task", "strategy"])["p_bootstrap"].transform(lambda p: holm(p.to_numpy()))
av["p_holm_all"] = av.groupby("task")["p_bootstrap"].transform(lambda p: holm(p.to_numpy()))
av["sig_holm_per_strategy"] = av["p_holm_per_strategy"] < ALPHA
av["sig_holm_all"] = av["p_holm_all"] < ALPHA
av.to_csv(os.path.join(d, "bootstrap_extended_vs_reference.csv"), index=False)

b = pd.read_csv(os.path.join(d, "bootstrap_10000.csv"))
ldev = pd.read_csv(os.path.join(d, "bootstrap_extended_local.csv"))
ldev = ldev[(ldev.comparison == "FG_extended-LOCAL-DEV") & (ldev.variant_local == "a")]
lcom = pd.read_csv(os.path.join(d3, "bootstrap_local_d_e.csv"))
lcom = lcom[(lcom.comparison == "FC_extended-LOCAL-COM") & (lcom.variant_local == "d")]
loc = pd.concat([ldev, lcom], ignore_index=True).sort_values(["dataset", "model", "task"], kind="stable")
rows = []


def count(id_, desc, sub, sentence, favour_txt="in favour of the first term (federated / extended / CC)"):
    sub = sub.copy()
    sub["p_holm_sub"] = holm(sub["p_bootstrap"].to_numpy())
    fav = in_favour(sub)
    nom, hol = sub["p_bootstrap"] < ALPHA, sub["p_holm_sub"] < ALPHA
    rows.append({"id": id_, "description": desc, "m": len(sub),
                  "nominal_in_favour": int((nom & fav).sum()), "nominal_against": int((nom & ~fav).sum()),
                  "holm_in_favour": int((hol & fav).sum()), "holm_against": int((hol & ~fav).sum()),
                  "ci_excludes_zero": int(sub["excludes_zero"].sum()), "direction_in_favour": favour_txt,
                  "sentence_in_paper": sentence,
                  "detail": "; ".join(f"{r.dataset}/{r.model}/{r.comparison}"
                                       f" {r.estimate:+.3f} p={r.p_bootstrap:.4f} pH={r.p_holm_sub:.4f}" for r in sub.itertuples())})


# 1. families of the extended-vs-reference table
for task_name, nt in (("coordinates", "coord"), ("floor", "floor")):
    for strat in ("FG", "CC", "FC"):
        count(f"1_{strat}_{nt}", f"{strat}_ext - {strat}_ref, {task_name} (Holm per strategy)",
               av[(av.task == task_name) & (av.strategy == strat)],
               "2000 resamples: 11 (FG), 6 (CC), 9 (FC) significant in coordinates" if task_name == "coordinates" else "",
               "in favour of the extended")
    count(f"1_all_{nt}", f"FG/CC/FC ext - ref, {task_name}, all joined", av[av.task == task_name], "", "in favour of the extended")
count("1_FCext-FGext_xgb_mlp", "extended FC - FG, coordinates, XGB and MLP",
       b[(b.config_set == "extended") & (b.comparison == "FC-FG") & (b.task == "coordinates") & b.model.isin(["xgboost", "mlp"])],
       "significant in 9 of 10", "in favour of FC")
# 2. sentences of the paper
R = b[b.config_set == "reference"]
count("a", "reference FC - FG, coordinates, XGB and MLP",
       R[(R.comparison == "FC-FG") & (R.task == "coordinates") & R.model.isin(["xgboost", "mlp"])],
       "8 of 10 significant improvements", "in favour of FC")
count("b", "reference I=(FC-FG)-(CC-CG), coordinates, XGB and MLP",
       R[(R.comparison == "I=(FC-FG)-(CC-CG)") & (R.task == "coordinates") & R.model.isin(["xgboost", "mlp"])],
       "negative and significant in 7 of 10, positive in 0", "in favour = negative I (FC gains more than CC)")
count("c", "reference CC - CG, coordinates, 15",
       R[(R.comparison == "CC-CG") & (R.task == "coordinates")], "", "in favour = CC improves")
sel_loc = lambda t: R[(R.task == t) & ((R.model == "mlp") & R.comparison.isin(["FG-LOCAL-DEV", "FC-LOCAL-COM"]) |
                                       (R.model == "xgboost") & R.comparison.isin(["FG-LOCAL-DEV_mcw1", "FC-LOCAL-COM_mcw1"]))]
count("d", "reference FG-LOCAL-DEV and FC-LOCAL-COM, coordinates, XGB (mcw1) and MLP", sel_loc("coordinates"),
       "no significant improvement", "in favour of the federated")
count("e", "reference FG-LOCAL-DEV and FC-LOCAL-COM, floor, XGB (mcw1) and MLP", sel_loc("floor"),
       "federated better in 4, worse in 2", "in favour of the federated")
count("f", "reference KNN FG-LOCAL-DEV, coordinates",
       R[(R.comparison == "FG-LOCAL-DEV") & (R.task == "coordinates") & (R.model == "knn")],
       "better in 3, worse in DLULIB", "in favour of the federated")
count("g", "extended vs local: FG_ext-LDEV (variant a) and FC_ext-LCOM (variant d), coordinates, XGB and MLP",
       loc[(loc.task == "coordinates") & loc.model.isin(["xgboost", "mlp"])],
       "", "in favour of the federated")
rc = pd.DataFrame(rows)
rc.to_csv(os.path.join(d, "counts_in_text.csv"), index=False)
pd.set_option("display.width", 250)
print(rc.drop(columns=["detail"]).to_string())
print("max |estimate - pub2000|:", float(av["diff_vs_pub2000"].abs().max()))
print(av.groupby(["task", "strategy"])[["ci_excludes_zero_pub2000", "sig_nominal_pub2000", "sig_nominal",
                                           "sig_holm_per_strategy", "sig_holm_all"]].sum().to_string())
