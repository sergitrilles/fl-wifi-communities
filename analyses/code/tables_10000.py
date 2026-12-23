"""Every contrast that the article marks with an asterisk or counts (Tables II and III and supplement Tables S1-S4 and S6)
with 10000 resamples, next to its 2000-resample version.

Inputs (all paired bootstraps by test reference position, seed 42):
  sec22/bootstrap_strategies.csv            2000 resamples, strategies and LOCAL baselines (reference + extended)
  sec22/bootstrap_baselines_xgb_mcw1.csv    2000 resamples, XGBoost LOCAL baselines with min_child_weight = 1
  sec23/bootstrap_10000.csv                  10000 resamples, the same contrasts (and the mcw1 ones)
  sec23/bootstrap_extended_vs_reference.csv 10000 resamples, extended - reference of the same strategy, with the
                                                 2000-resample values of statistics_per_combination.csv (*_pub2000)
Outputs: tables_10000.csv, changes_2000_to_10000.csv
Usage: python tables_10000.py <folder with sec22/ and sec23/> <output folder>
"""
import os
import sys

import numpy as np
import pandas as pd

base, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
K = ["dataset", "task", "model", "comparison", "config_set"]

b2 = pd.concat([pd.read_csv(os.path.join(base, "sec22", "bootstrap_strategies.csv")),
                pd.read_csv(os.path.join(base, "sec22", "bootstrap_baselines_xgb_mcw1.csv"))], ignore_index=True)
b10 = pd.read_csv(os.path.join(base, "sec23", "bootstrap_10000.csv"))
m = b10.merge(b2[K + ["estimate", "ci_low", "ci_high", "excludes_zero"]], on=K, how="left", suffixes=("", "_2000"))
assert m["estimate_2000"].notna().all(), "contrast without its 2000-resample version"
assert np.allclose(m["estimate"], m["estimate_2000"], atol=1e-9), "point estimates differ"

av = pd.read_csv(os.path.join(base, "sec23", "bootstrap_extended_vs_reference.csv"))
av = av.rename(columns={"ci_low_pub2000": "ci_low_2000", "ci_high_pub2000": "ci_high_2000", "estimate_pub2000": "estimate_2000",
                        "p_bootstrap_pub2000": "p_bootstrap_2000"})
av["excludes_zero_2000"] = (av["ci_low_2000"] > 0) | (av["ci_high_2000"] < 0)
av["config_set"] = "extended_vs_reference"
assert np.allclose(av["estimate"], av["estimate_2000"], atol=1e-9)

all_rows = pd.concat([m, av[K + ["strategy", "unit", "estimate", "ci_low", "ci_high", "excludes_zero", "p_bootstrap",
                              "estimate_2000", "ci_low_2000", "ci_high_2000", "excludes_zero_2000", "p_bootstrap_2000", "config_selected"]]],
                  ignore_index=True)


def in_favour(r):
    """+1 if the first term of the contrast is better, -1 if worse (only when the CI excludes 0)."""
    if not r["excludes_zero"]:
        return 0
    s = -1 if r["task"] == "coordinates" else 1          # RMSE: lower is better; FDR: higher is better
    return int(np.sign(r["estimate"]) * s)


# ---------------------------------------------------------------- cells of the article
rows = []


def add(table, cell, sub):
    for _, r in sub.iterrows():
        rows.append({"table": table, "cell": cell, **{c: r[c] for c in K}, "unit": r["unit"],
                      "estimate": r["estimate"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "p_bootstrap": r["p_bootstrap"],
                      "asterisk_10000": bool(r["excludes_zero"]), "ci_low_2000": r["ci_low_2000"], "ci_high_2000": r["ci_high_2000"],
                      "asterisk_2000": bool(r["excludes_zero_2000"]), "changes": bool(r["excludes_zero"]) != bool(r["excludes_zero_2000"]),
                      "in_favour_first_term": in_favour(r)})


ref, ext_tab = all_rows[all_rows["config_set"] == "reference"], all_rows[all_rows["config_set"] == "extended"]
coord, floor = (lambda d: d[d["task"] == "coordinates"]), (lambda d: d[d["task"] == "floor"])
# Table II (coordinates) and III (floor): asterisk in CC if CC-CG excludes 0 and in FC if FC-FG excludes 0
for table, f in (("II", coord), ("III", floor)):
    add(table, "CC (CC-CG)", f(ref[ref["comparison"] == "CC-CG"]))
    add(table, "FC (FC-FG)", f(ref[ref["comparison"] == "FC-FG"]))
# Table S6: each extended FG/CC/FC against the reference of the same strategy (coordinates and floor)
for strat in ("FG", "CC", "FC"):
    add("S6", f"{strat}_ext", all_rows[all_rows["comparison"] == f"{strat}_ext-{strat}_ref"])
# S1: reference versus local baselines (XGBoost with min_child_weight = 1), coordinates and floor
s1 = ref[((ref["model"] != "xgboost") & ref["comparison"].isin(["FG-LOCAL-DEV", "FC-LOCAL-COM"])) |
         ((ref["model"] == "xgboost") & ref["comparison"].isin(["FG-LOCAL-DEV_mcw1", "FC-LOCAL-COM_mcw1"]))]
for c in ("FG-LOCAL-DEV", "FC-LOCAL-COM"):
    add("S1", c, s1[s1["comparison"].str.startswith(c)])
FIVE = ["CC-CG", "FC-FG", "FC-CC", "FG-CG", "I=(FC-FG)-(CC-CG)"]
for c in FIVE:
    add("S2", c, coord(ref[ref["comparison"] == c]))
    add("S3", c, floor(ref[ref["comparison"] == c]))
    add("S4", c, coord(ext_tab[ext_tab["comparison"] == c]))
t = pd.DataFrame(rows)
t.to_csv(os.path.join(out, "tables_10000.csv"), index=False)

# ---------------------------------------------------------------- every contrast whose classification changes
all_rows["changes"] = all_rows["excludes_zero"].astype(bool) != all_rows["excludes_zero_2000"].astype(bool)
tab_of = t.groupby(K)["table"].apply(lambda s: ",".join(sorted(set(s)))).rename("tables").reset_index()
c = all_rows[all_rows["changes"]].merge(tab_of, on=K, how="left")
c["tables"] = c["tables"].fillna("(not in the paper)")
c["direction"] = np.where(c["excludes_zero"], "excludes 0 with 10000", "no longer excludes 0 with 10000")
cols = ["tables", *K, "unit", "estimate", "ci_low_2000", "ci_high_2000", "ci_low", "ci_high", "p_bootstrap", "direction"]
c[cols].sort_values(["tables", "config_set", "comparison", "dataset", "model", "task"]).to_csv(
    os.path.join(out, "changes_2000_to_10000.csv"), index=False)
print(f"tables_10000.csv: {len(t)} rows; changes: {len(c)} of {len(all_rows)} contrasts "
      f"({int(t['changes'].sum())} cells of the article)")
print(t[t["changes"]][["table", "cell", "dataset", "model", "task", "estimate", "ci_low_2000", "ci_high_2000", "ci_low", "ci_high",
                      "asterisk_2000", "asterisk_10000"]].to_string())
