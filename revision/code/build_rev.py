import json, sys, re
src, cell, out = sys.argv[1], sys.argv[2], sys.argv[3]
nb = json.load(open(src, encoding="utf-8"))
code = open(cell, encoding="utf-8").read()
partes = re.split(r"\n(?=# -{20,} )", code)
nb["cells"].append({"cell_type": "markdown", "metadata": {}, "source": ["## 22. Revision experiments\n", "\n", "Bootstrap between strategies, baselines, seeds, matched-capacity FG and leave-one-device-out. Outputs in `revision/`."]})
for p in partes:
    nb["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": p.splitlines(keepends=True)})
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out, len(partes), "cells added")
