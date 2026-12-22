"""Reference positions per partition (Table I).

Runs the preparation cells of a dataset notebook as they are (from the first cell to the check that no position is
shared between partitions), so the subset and the split are those of the paper, and counts the distinct positions in
train, validation and test. Coordinates are rounded to 3 decimals, as in the split. Nothing is trained.

Needs the original data files and the pinned scikit-learn (1.10.0). Run it from a folder with dataset/ inside: the
configuration cell creates an empty dataset/kmeans_models/ folder there.

Usage: python count_positions.py <dataset>.ipynb <output>.csv
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import sklearn

notebook, output = sys.argv[1], sys.argv[2]
END = "no position shared between train / val / test"
SIZES = {"TUT": (1340, 536, 801), "TUJI": (4454, 1779, 2666), "UJIIndoorLoc": (1313, 526, 789),
           "SODIndoorLoc": (6130, 2420, 3680), "DLULIB": (3162, 1254, 1824)}   # fingerprints in Table I

with open(notebook, encoding="utf-8") as f:
    cells = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
last = next(i for i, c in enumerate(cells) if END in c)
ns = {"__name__": "__main__"}
for c in cells[:last + 1]:
    exec(compile(c, notebook, "exec"), ns)

ds = os.path.splitext(os.path.basename(notebook))[0]
d = ns["data"].assign(_x=lambda t: t["Pos_x"].round(3), _y=lambda t: t["Pos_y"].round(3))
xy = {s: set(zip(g["_x"], g["_y"])) for s, g in d.groupby("SPLIT")}
row = {"dataset": ds, "sklearn": sklearn.__version__}
for s in ("train", "val", "test"):
    g = d[d["SPLIT"] == s]
    row[f"fingerprints_{s}"] = len(g)
    row[f"positions_xy_{s}"] = len(xy[s])
    row[f"positions_floor_xy_{s}"] = len(g[["Floor_ID", "_x", "_y"]].drop_duplicates())
row["positions_xy_total"] = len(set().union(*xy.values()))
row["positions_floor_xy_total"] = len(d[["Floor_ID", "_x", "_y"]].drop_duplicates())
row["xy_test_in_train"] = len(xy["test"] & xy["train"])
row["xy_test_in_val"] = len(xy["test"] & xy["val"])
row["xy_val_in_train"] = len(xy["val"] & xy["train"])

obtained = tuple(row[f"fingerprints_{s}"] for s in ("train", "val", "test"))
if obtained != SIZES[ds]:
    sys.exit(f"{ds}: partition sizes {obtained}, expected {SIZES[ds]}. Check the data files and the scikit-learn version.")
pd.DataFrame([row]).to_csv(output, index=False)
print(pd.Series(row).to_string())
