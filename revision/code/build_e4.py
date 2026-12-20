# Build the E4 notebook of one D2 partition: D2 notebook (sections 1-19, split seed and tuning of seed 42)
# + definitions of sections 20 and 21 from the run3 notebook (EJECUTAR_AMPLIACIONES / EJECUTAR_PUBLICACION = False)
# + e4_cell.py.
import json, sys
d2_nb, run3_nb, cell, out = sys.argv[1:5]
a = json.load(open(d2_nb, encoding="utf-8"))
b = json.load(open(run3_nb, encoding="utf-8"))
src = lambda c: "".join(c["source"])
celdas = [c for c in a["cells"] if "PUB_DATASET_D2" not in src(c)]
i0 = [i for i, c in enumerate(b["cells"]) if c["cell_type"] == "code" and "EJECUTAR_AMPLIACIONES = True" in src(c)][0]
i1 = [i for i, c in enumerate(b["cells"]) if c["cell_type"] == "code" and "21.3 STATISTICAL TESTS" in src(c)][0]
n_rep = {"amp": 0, "pub": 0}
for c in b["cells"][i0:i1]:
    if c["cell_type"] != "code":
        continue
    s = src(c)
    if "EJECUTAR_AMPLIACIONES = True" in s:
        s = s.replace("EJECUTAR_AMPLIACIONES = True", "EJECUTAR_AMPLIACIONES = False"); n_rep["amp"] += 1
    if "EJECUTAR_PUBLICACION = True" in s:
        s = s.replace("EJECUTAR_PUBLICACION = True", "EJECUTAR_PUBLICACION = False"); n_rep["pub"] += 1
    celdas.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)})
assert n_rep == {"amp": 1, "pub": 1}, n_rep
celdas.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": open(cell).read().splitlines(True)})
for c in celdas:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
a["cells"] = celdas
json.dump(a, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out, len(celdas), "cells")
