"""Add one of the analysis cells to a dataset notebook.

    python add_cells.py TUT.ipynb sec22_cell.py TUT_sec22.ipynb
    python add_cells.py TUT_sec22.ipynb sec23_cell.py TUT_sec23.ipynb --after-setup

Without --after-setup the cell is appended at the end (section 22, split into several cells at the
"# ------" markers). With --after-setup the notebook is cut right after the section 22 setup cell and
the new cell is added there, so the setup of section 22 is the only part of it that runs again.
"""
import json
import re
import sys

src, cell, out = sys.argv[1:4]
after_setup = "--after-setup" in sys.argv[4:]

nb = json.load(open(src, encoding="utf-8"))
code = open(cell, encoding="utf-8").read()


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


if after_setup:
    i = [i for i, c in enumerate(nb["cells"]) if "SEC22_PARTS = os.environ" in "".join(c["source"])][0]
    nb["cells"] = nb["cells"][:i + 1] + [code_cell(code)]
else:
    nb["cells"].append({"cell_type": "markdown", "metadata": {},
                        "source": ["## 22. Additional analyses\n", "\n",
                                   "Bootstrap between strategies, baselines, seeds, matched-capacity FG and "
                                   "leave-one-device-out. Outputs in `sec22/`."]})
    for part in re.split(r"\n(?=# -{20,} )", code):
        nb["cells"].append(code_cell(part))

json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out, len(nb["cells"]), "cells")
