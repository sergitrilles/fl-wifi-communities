"""Reference positions per partition (Table I).

Runs the preparation cells of a dataset notebook as they are (from the first cell to the check that no position is
shared between partitions), so the subset and the split are those of the paper, and counts the distinct positions in
train, validation and test. Coordinates are rounded to 3 decimals, as in the split. Nothing is trained.

Needs the original data files and the pinned scikit-learn (1.10.0). Run it from a folder with dataset/ inside: the
configuration cell creates an empty dataset/kmeans_models/ folder there.

Usage: python contar_posiciones.py <dataset>.ipynb <output>.csv
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import sklearn

cuaderno, salida = sys.argv[1], sys.argv[2]
FIN = "no position shared between train / val / test"
TAMANOS = {"TUT": (1340, 536, 801), "TUJI": (4454, 1779, 2666), "UJIIndoorLoc": (1313, 526, 789),
           "SODIndoorLoc": (6130, 2420, 3680), "DLULIB": (3162, 1254, 1824)}   # fingerprints in Table I

with open(cuaderno, encoding="utf-8") as f:
    celdas = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
ultima = next(i for i, c in enumerate(celdas) if FIN in c)
ns = {"__name__": "__main__"}
for c in celdas[:ultima + 1]:
    exec(compile(c, cuaderno, "exec"), ns)

ds = os.path.splitext(os.path.basename(cuaderno))[0]
d = ns["data"].assign(_x=lambda t: t["Pos_x"].round(3), _y=lambda t: t["Pos_y"].round(3))
xy = {s: set(zip(g["_x"], g["_y"])) for s, g in d.groupby("SPLIT")}
fila = {"dataset": ds, "sklearn": sklearn.__version__}
for s in ("train", "val", "test"):
    g = d[d["SPLIT"] == s]
    fila[f"huellas_{s}"] = len(g)
    fila[f"posiciones_xy_{s}"] = len(xy[s])
    fila[f"posiciones_planta_xy_{s}"] = len(g[["Floor_ID", "_x", "_y"]].drop_duplicates())
fila["posiciones_xy_total"] = len(set().union(*xy.values()))
fila["posiciones_planta_xy_total"] = len(d[["Floor_ID", "_x", "_y"]].drop_duplicates())
fila["xy_test_en_train"] = len(xy["test"] & xy["train"])
fila["xy_test_en_val"] = len(xy["test"] & xy["val"])
fila["xy_val_en_train"] = len(xy["val"] & xy["train"])

obtenido = tuple(fila[f"huellas_{s}"] for s in ("train", "val", "test"))
if obtenido != TAMANOS[ds]:
    sys.exit(f"{ds}: partition sizes {obtenido}, expected {TAMANOS[ds]}. Check the data files and the scikit-learn version.")
pd.DataFrame([fila]).to_csv(salida, index=False)
print(pd.Series(fila).to_string())
