import json, sys
src, out = sys.argv[1], sys.argv[2]
nb = json.load(open(src, encoding="utf-8"))
cells, done = [], {"split": 0, "tuning": 0}
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and "RUN_EXTENDED = True" in s:
        break                                    # drop sections 20 and 21
    if c["cell_type"] == "code" and "SPLIT_FRACTIONS, N_FOLDS, RANDOM_SEED)" in s:
        s = 'SPLIT_SEED = int(os.environ.get("SPLIT_SEED", "42"))\n' + s.replace("SPLIT_FRACTIONS, N_FOLDS, RANDOM_SEED)", "SPLIT_FRACTIONS, N_FOLDS, SPLIT_SEED)")
        done["split"] += 1
    if c["cell_type"] == "code" and "for d in (dir_prepared, dir_tuning, dir_runs, dir_pred, dir_summary):" in s:
        s += ('\n# other partitions: reuse the seed-42 hyperparameters (no new tuning)\nimport shutil, glob as _glob\n'
              'for _f in _glob.glob(os.path.join(os.environ.get("TUNING_FROM", "-"), "*_best.json")):\n'
              '    shutil.copy(_f, dir_tuning)\nprint("tuning copied:", len(_glob.glob(os.path.join(dir_tuning, "*_best.json"))))\n')
        done["tuning"] += 1
    c["source"] = s.splitlines(keepends=True)
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
    cells.append(c)
assert done == {"split": 1, "tuning": 1}, done
summary = '''# partition summary: metrics at the K chosen on validation for this partition
rows = []
for model in MODELS:
    for task in TASKS:
        for strat in STRAT_ORDER:
            k = K_SEL.get((model, task, strat)) if strat in ("CC", "FC") else None
            for s in ("val", "test"):
                r = row_run(df_runs, model, task, strat, k, s)
                if r is None:
                    continue
                rows.append({"dataset": PUB_DATASET_PART, "seed_partition": SPLIT_SEED, "model": model, "task": task,
                              "strategy": strat, "K": k, "split": s,
                              **{c: r[c] for c in ("RMSE", "ME", "P90", "FDR") if c in r.index}})
pd.DataFrame(rows).to_csv("partition_summary.csv", index=False)
print(pd.DataFrame(rows).query("split == 'test'"))
'''
ds = src.split("/")[-1].replace(".ipynb", "")
cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
               "source": (f'PUB_DATASET_PART = "{ds}"\n' + summary).splitlines(keepends=True)})
nb["cells"] = cells
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out, len(cells), "cells")
