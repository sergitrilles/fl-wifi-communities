"""Joins the per-dataset sec23 CSVs and applies Holm (alpha 0.05).
Usage: python combine_sec23.py <folder with <dataset>/*.csv> <output folder>"""
import sys, os, glob, json
import numpy as np
import pandas as pd

trn, sal = sys.argv[1], sys.argv[2]
os.makedirs(sal, exist_ok=True)
ALPHA = 0.05


def join(name):
    fs = sorted(glob.glob(os.path.join(trn, "*", name)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


TASK_LABEL = {"coordinates": "coord", "floor": "floor"}

# ---------------- analysis 2
b = join("bootstrap_10000.csv")
b["id"] = np.arange(len(b))
fams = []
for (config_set, comp, task_name), s in b.groupby(["config_set", "comparison", "task"]):
    fams.append((f"i|{config_set}|{comp}|{TASK_LABEL[task_name]}", s))
for task_name, s in b[(b.config_set == "extended") & b.comparison.isin(["CC-CG", "FC-FG", "FG-CG"])].groupby("task"):
    fams.append((f"ii|extended|CC-CG+FC-FG+FG-CG|{TASK_LABEL[task_name]}", s))
ref4 = ["FC-FG", "CC-CG", "FG-LOCAL-DEV", "FC-LOCAL-COM"]
for task_name, s in b[(b.config_set == "reference") & b.comparison.isin(ref4)].groupby("task"):
    fams.append((f"iii|reference|FC-FG+CC-CG+FG-LOCAL-DEV+FC-LOCAL-COM|{TASK_LABEL[task_name]}", s))
# iii with the XGBoost local baselines at min_child_weight = 1
ref4m = ["FC-FG", "CC-CG", "FG-LOCAL-DEV_mcw1", "FC-LOCAL-COM_mcw1"]
sm = b[(b.config_set == "reference") & (b.comparison.isin(ref4m) |
       (b.comparison.isin(["FG-LOCAL-DEV", "FC-LOCAL-COM"]) & (b.model != "xgboost")))]
for task_name, s in sm.groupby("task"):
    fams.append((f"iii_mcw1|reference|FC-FG+CC-CG+FG-LOCAL-DEV+FC-LOCAL-COM (xgb mcw1)|{TASK_LABEL[task_name]}", s))

rows = []
for name, s in fams:
    s = s.copy()
    s["holm_family"] = name
    s["m_family"] = len(s)
    s["p_holm"] = holm(s["p_bootstrap"].to_numpy())
    s["significant_nominal"] = s["p_bootstrap"] < ALPHA
    s["significant_holm"] = s["p_holm"] < ALPHA
    rows.append(s)
h = pd.concat(rows, ignore_index=True)
h["matches_ci_nominal"] = h["significant_nominal"] == h["excludes_zero"]
h.drop(columns=["id"]).to_csv(os.path.join(sal, "bootstrap_10000_holm.csv"), index=False)
res = h.groupby("holm_family").agg(m=("p_holm", "size"), nominal=("significant_nominal", "sum"),
                                    holm=("significant_holm", "sum"), ci_excludes_zero=("excludes_zero", "sum")).reset_index()
res.to_csv(os.path.join(sal, "bootstrap_10000_holm_summary.csv"), index=False)
b.drop(columns=["id"]).to_csv(os.path.join(sal, "bootstrap_10000.csv"), index=False)

# ---------------- analysis 1 (Holm per comparison x local variant x task, across datasets and models, as extra info)
a = join("bootstrap_extended_local.csv")
if len(a):
    a["holm_family"] = a["comparison"] + "|" + a["variant_local"] + "|" + a["task"].map(TASK_LABEL)
    a["p_holm"] = a.groupby("holm_family")["p_bootstrap"].transform(lambda p: holm(p.to_numpy()))
    a["significant_holm"] = a["p_holm"] < ALPHA
    a.to_csv(os.path.join(sal, "bootstrap_extended_local.csv"), index=False)
for n in ("grid_local_validation.csv", "communication_knn_real.csv", "communication_xgb_real.csv",
          "lodo_per_device.csv", "uji_fc_mlp_floor_K3_K4.csv"):
    t = join(n)
    if len(t):
        t.to_csv(os.path.join(sal, n), index=False)
k, x = join("communication_knn_real.csv"), join("communication_xgb_real.csv")
if len(k) and len(x):
    pd.concat([k, x], ignore_index=True).to_csv(os.path.join(sal, "communication_real.csv"), index=False)
times = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in glob.glob(os.path.join(trn, "*", "times.json"))}
json.dump(times, open(os.path.join(sal, "times.json"), "w"), indent=2)
print(res.to_string())
