"""Combine the per-dataset CSVs of section 24 and build the comparison tables.
Usage: python combine_sec24.py <folder with per_dataset/, stability_local_raw.csv and overlap_stability.csv> <folder with sec22/ and sec23/> <output folder>
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

src, base, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)


def joined(name):
    fs = sorted(glob.glob(os.path.join(src, "per_dataset", "*", name)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


# ---------------------------------------------------------------- E1
e1 = joined("bootstrap_local_d_e.csv")
r2 = pd.read_csv(os.path.join(base, "sec23", "bootstrap_extended_local.csv"))
r2 = r2[r2["comparison"] == "FC_extended-LOCAL-COM"]
r2b = r2[r2["variant_local"] == "b"].set_index(["dataset", "task", "model"])
chk = e1[e1["variant_local"] == "b"].set_index(["dataset", "task", "model"])
diff = (chk["estimate"] - r2b.loc[chk.index, "estimate"]).abs()
print("E1: b recomputed vs section 23 b, max |diff| =", float(diff.max()))
e1["b_reproduce_sec23"] = e1.apply(lambda r: bool(diff.loc[(r["dataset"], r["task"], r["model"])] < 1e-9), axis=1)
# add variants a and c of section 23 for comparison
r2ac = r2[r2["variant_local"].isin(["a", "c"])][["dataset", "task", "model", "variant_local", "estimate", "ci_low", "ci_high",
                                                   "excludes_zero", "p_bootstrap", "value_a", "value_b", "params_local"]]
r2ac = r2ac.assign(comparison="FC_extended-LOCAL-COM", origin="sec23")
e1 = e1.assign(origin="sec24")
e1_all = pd.concat([e1, r2ac], ignore_index=True)
order = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
e1_all = e1_all.sort_values(["dataset", "model", "task", "variant_local"], key=lambda s: s.map(order) if s.name == "variant_local" else s)
e1_all.to_csv(os.path.join(out, "bootstrap_local_d_e.csv"), index=False)
joined("grid_local_e.csv").to_csv(os.path.join(out, "grid_local_e.csv"), index=False)

# ---------------------------------------------------------------- E3
lr = joined("lodo_refitted.csv")
lo = pd.read_csv(os.path.join(base, "sec22", "lodo.csv"))
lo["device_excluded"] = lo["device_excluded"].astype(str)
lr["device_excluded"] = lr["device_excluded"].astype(str)
k = ["dataset", "device_excluded", "model", "strategy"]
m = lr.merge(lo[k + ["RMSE", "router_acc_test", "coverage_test"]], on=k, suffixes=("", "_lodo_original"))
m = m.rename(columns={"RMSE": "RMSE_refitted", "router_acc_test": "router_acc_test_refitted", "coverage_test": "coverage_test_refitted"})
m["change_RMSE_m"] = m["RMSE_refitted"] - m["RMSE_lodo_original"]
m.to_csv(os.path.join(out, "lodo_refitted.csv"), index=False)
joined("lodo_router_K.csv").to_csv(os.path.join(out, "lodo_router_K.csv"), index=False)

# ---------------------------------------------------------------- stability on the extra partitions
joined("seeds_ddof1.csv").to_csv(os.path.join(out, "seeds_ddof1.csv"), index=False)
stab = pd.read_csv(os.path.join(src, "stability_local_raw.csv"))
sol = pd.read_csv(os.path.join(src, "overlap_stability.csv"))
stab = stab.merge(sol[["dataset", "seed_partition", "samples_extra_per_overlap"]], on=["dataset", "seed_partition"], how="left")
stab.loc[~stab["comparison"].str.startswith("FC_ext"), "samples_extra_per_overlap"] = np.nan
chk42 = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(src, "per_dataset", "*", "stability_seed42_check.csv"))])
chk42 = chk42.merge(sol[["dataset", "seed_partition", "samples_extra_per_overlap"]], on=["dataset", "seed_partition"], how="left")
stab = pd.concat([chk42.assign(note="reference partition (seed 42), check"), stab], ignore_index=True)
stab.loc[~stab["comparison"].str.startswith("FC_ext"), "samples_extra_per_overlap"] = np.nan
stab.sort_values(["dataset", "comparison", "variant_local", "seed_partition"]).to_csv(os.path.join(out, "stability_local.csv"), index=False)

times = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in glob.glob(os.path.join(src, "per_dataset", "*", "times.json"))}
json.dump(times, open(os.path.join(out, "times.json"), "w"), indent=2)
print("done")
