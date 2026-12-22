"""Small extra tables of section 24.
(i)   SODIndoorLoc KNN coordinates: FC_ext - FG_ext (10000 resamples, Holm over its family of 15).
(ii)  fg_capacity.csv: trees per output at the chosen cycle versus the maximum, per dataset.
(iii) standard deviation across seeds with ddof = 1: cg_seeds.csv (CG) and seeds_ddof1.csv (reference-equivalent
      and chosen extended configurations, from the X part of sec24_cell.py).
Usage: python extra_tables.py <folder with sec22/, sec23/ and sec24/>
"""
import os
import sys

import numpy as np
import pandas as pd

base = sys.argv[1]
out = os.path.join(base, "sec24")

h = pd.read_csv(os.path.join(base, "sec23", "bootstrap_10000_holm.csv"))
x = h[(h["holm_family"] == "i|extended|FC-FG|coord") & (h["dataset"] == "SODIndoorLoc") & (h["model"] == "knn")]
x = x[["dataset", "model", "task", "comparison", "config_set", "estimate", "ci_low", "ci_high", "p_bootstrap", "m_family",
       "p_holm", "significant_holm", "value_a", "value_b"]].assign(contrast="FC_ext-FG_ext")
x.to_csv(os.path.join(out, "extra_i_sod_knn_fc_fg_extended.csv"), index=False)

f = pd.read_csv(os.path.join(base, "sec22", "fg_capacity.csv"))
f = f[f["model"] == "xgboost"].copy()
f["local_rounds"] = f["config"].str.extract(r"local_rounds=(\d+)").astype(int)
f["n_clients"] = (f["trees_per_output_max"] / (f["rounds_or_cycles"] * f["local_rounds"])).round().astype(int)
f["trees_per_output_cycle_selected"] = f["best_cycle"] * f["n_clients"] * f["local_rounds"]
f["fraction_of_max_%"] = 100 * f["trees_per_output_cycle_selected"] / f["trees_per_output_max"]
f["trees_per_output_cycle_selected_ref"] = f["best_cycle_ref"] * f["n_clients"] * f["local_rounds"]
f[["dataset", "task", "config", "n_clients", "local_rounds", "rounds_or_cycles", "best_cycle", "trees_per_output_cycle_selected",
   "trees_per_output_max", "trees_CG", "fraction_of_max_%", "cycles_ref", "best_cycle_ref",
   "trees_per_output_cycle_selected_ref", "trees_per_output_ref"]].to_csv(os.path.join(out, "extra_ii_fg_capacity_trees.csv"), index=False)

c = pd.read_csv(os.path.join(base, "sec22", "cg_seeds.csv"))
c = c[c["split"] == "test"].copy()
c["value"] = np.where(c["task"] == "coordinates", c["RMSE"], c["FDR"])
g = c.groupby(["dataset", "model", "task"])["value"]
cg = pd.DataFrame({"n_seeds": g.size(), "seeds": c.groupby(["dataset", "model", "task"])["seed"].apply(lambda s: str(sorted(s))),
                   "test_mean": g.mean(), "sd_ddof0": g.std(ddof=0), "sd_ddof1": g.std(ddof=1)}).reset_index()
cg.insert(3, "strategy", "CG")
cg.insert(4, "origin", "cg_seeds (section 22, D1)")
s = pd.read_csv(os.path.join(out, "seeds_ddof1.csv"))
all_ = pd.concat([cg, s], ignore_index=True)
all_["reason_fewer_than_3"] = ""
minus = all_["n_seeds"] < 3
all_.loc[minus & (all_["model"] == "knn"), "reason_fewer_than_3"] = "KNN is deterministic: not repeated with other seeds"
all_.to_csv(os.path.join(out, "extra_iii_seeds_ddof1.csv"), index=False)
print(x.to_string())
print(f.to_string())
print(all_[all_["model"] != "knn"].to_string())
