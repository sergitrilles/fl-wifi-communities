import json, sys
src, out = sys.argv[1], sys.argv[2]
nb = json.load(open(src, encoding="utf-8"))
celdas, hecho = [], {"split": 0, "tuning": 0}
for c in nb["cells"]:
    s = "".join(c["source"])
    if c["cell_type"] == "code" and "EJECUTAR_AMPLIACIONES = True" in s:
        break                                    # drop sections 20 and 21
    if c["cell_type"] == "code" and "SPLIT_FRACTIONS, N_FOLDS, RANDOM_SEED)" in s:
        s = 'SPLIT_SEED = int(os.environ.get("SPLIT_SEED", "42"))\n' + s.replace("SPLIT_FRACTIONS, N_FOLDS, RANDOM_SEED)", "SPLIT_FRACTIONS, N_FOLDS, SPLIT_SEED)")
        hecho["split"] += 1
    if c["cell_type"] == "code" and "for d in (dir_prepared, dir_tuning, dir_runs, dir_pred, dir_summary):" in s:
        s += ('\n# D2: reuse the seed-42 hyperparameters (no new tuning)\nimport shutil, glob as _glob\n'
              'for _f in _glob.glob(os.path.join(os.environ.get("TUNING_FROM", "-"), "*_best.json")):\n'
              '    shutil.copy(_f, dir_tuning)\nprint("tuning copied:", len(_glob.glob(os.path.join(dir_tuning, "*_best.json"))))\n')
        hecho["tuning"] += 1
    c["source"] = s.splitlines(keepends=True)
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
    celdas.append(c)
assert hecho == {"split": 1, "tuning": 1}, hecho
resumen = '''# D2 summary: metrics at the K chosen on validation for this partition
filas = []
for modelo in MODELOS:
    for tarea in TAREAS:
        for estr in ESTR_ORDEN:
            k = K_SEL.get((modelo, tarea, estr)) if estr in ("CC", "FC") else None
            for s in ("val", "test"):
                r = fila_run(df_runs, modelo, tarea, estr, k, s)
                if r is None:
                    continue
                filas.append({"dataset": PUB_DATASET_D2, "semilla_particion": SPLIT_SEED, "modelo": modelo, "tarea": tarea,
                              "estrategia": estr, "K": k, "split": s,
                              **{c: r[c] for c in ("RMSE", "ME", "P90", "FDR") if c in r.index}})
pd.DataFrame(filas).to_csv("particion_resumen.csv", index=False)
print(pd.DataFrame(filas).query("split == 'test'"))
'''
ds = src.split("/")[-1].replace(".ipynb", "")
celdas.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
               "source": (f'PUB_DATASET_D2 = "{ds}"\n' + resumen).splitlines(keepends=True)})
nb["cells"] = celdas
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out, len(celdas), "cells")
