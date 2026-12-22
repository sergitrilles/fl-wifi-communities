# Build the stability notebook of one extra partition: partition notebook (sections 1-19, split seed and tuning of seed 42)
# + definitions of sections 20 and 21 from the final notebook (RUN_EXTENDED / RUN_PAPER = False)
# + stability_cell.py.
import json, sys
part_nb, final_nb, cell, out = sys.argv[1:5]
a = json.load(open(part_nb, encoding="utf-8"))
b = json.load(open(final_nb, encoding="utf-8"))
src = lambda c: "".join(c["source"])
cells = [c for c in a["cells"] if "PUB_DATASET_PART" not in src(c)]
i0 = [i for i, c in enumerate(b["cells"]) if c["cell_type"] == "code" and "RUN_EXTENDED = True" in src(c)][0]
i1 = [i for i, c in enumerate(b["cells"]) if c["cell_type"] == "code" and "21.3 STATISTICAL TESTS" in src(c)][0]
n_rep = {"ext": 0, "pub": 0}
for c in b["cells"][i0:i1]:
    if c["cell_type"] != "code":
        continue
    s = src(c)
    if "RUN_EXTENDED = True" in s:
        s = s.replace("RUN_EXTENDED = True", "RUN_EXTENDED = False"); n_rep["ext"] += 1
    if "RUN_PAPER = True" in s:
        s = s.replace("RUN_PAPER = True", "RUN_PAPER = False"); n_rep["pub"] += 1
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)})
assert n_rep == {"ext": 1, "pub": 1}, n_rep
cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": open(cell).read().splitlines(True)})
for c in cells:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
a["cells"] = cells
json.dump(a, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out, len(cells), "cells")
