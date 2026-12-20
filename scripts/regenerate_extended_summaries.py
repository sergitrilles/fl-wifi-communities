"""Rebuild the section 20 summary tables of a run from its results log (ampliaciones/resultados.jsonl).

The notebooks write these tables in section 20. When section 21 later adds configurations to the log (for
instance the reference-equivalent ones), the tables written before are out of date. This script applies the
same selection rules as the notebooks (last log line per key, seed 42, best validation metric) to the complete
log and rewrites:

    ampliaciones/todas_las_configuraciones.csv
    ampliaciones/resumen_mejores.csv           (reference rows are kept, extension rows are recomputed)
    ampliaciones/variantes_zona_<task>.csv

Usage:
    python scripts/regenerate_extended_summaries.py --results results
"""
import argparse
import glob
import json
import os

import pandas as pd

RANDOM_SEED = 42
SELECTION_KEY = {"coordenadas": ("RMSE", "minimize"), "planta": ("FDR", "maximize")}


def load_log(path):
    reg = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            reg[r["clave"]] = r          # same rule as AMP_REG: the last line of a key wins, first position kept
    return pd.DataFrame([r for r in reg.values() if r.get("tipo") != "HP" and "modelo" in r])


def best_row(sub, task):
    key, direction = SELECTION_KEY[task]
    sub = sub.dropna(subset=[f"val_{key}"])
    if sub.empty:
        return None
    i = sub[f"val_{key}"].idxmin() if direction == "minimize" else sub[f"val_{key}"].idxmax()
    return sub.loc[i]


def final_selection(amp):
    rows = []
    for (_, task, _), sub in amp.groupby(["modelo", "tarea", "estrategia"]):
        r = best_row(sub, task)
        if r is not None:
            rows.append(r)
    return pd.DataFrame(rows)


def same(col, value):
    if isinstance(value, str):
        return col.fillna("-") == value
    if pd.isna(value):
        return col.isna()
    return col == value


def extension_rows(amp):
    base = amp[amp["semilla"] == RANDOM_SEED]
    out = []
    for _, r in final_selection(base).iterrows():
        key, _ = SELECTION_KEY[r["tarea"]]
        cfg = f"{r['familia']} | {r['entrenamiento']}"
        if r["estrategia"] in ("CC", "FC"):
            cfg += f" | {r['router']}/{r['inferencia']}"
        reps = amp[(amp["modelo"] == r["modelo"]) & (amp["tarea"] == r["tarea"]) & (amp["estrategia"] == r["estrategia"]) &
                   (amp["familia"] == r["familia"]) & (amp["entrenamiento"] == r["entrenamiento"]) &
                   same(amp["K"], r["K"]) & same(amp["router"], r["router"]) & same(amp["inferencia"], r["inferencia"])]
        t = reps[f"test_{key}"]
        out.append({"modelo": r["modelo"], "tarea": r["tarea"], "estrategia": r["estrategia"], "origen": "extension",
                    "config": cfg, "K": r["K"], **{c: r[c] for c in r.index if c.startswith(("val_", "test_"))},
                    f"test_{key}_media_semillas": float(t.mean()), f"test_{key}_sd_semillas": float(t.std(ddof=0)),
                    "n_semillas": int(len(t)), "comm_MB": r.get("comm_MB")})
    return pd.DataFrame(out)


def zone_variants(amp, task):
    key, direction = SELECTION_KEY[task]
    sub = amp[(amp["semilla"] == RANDOM_SEED) & (amp["tarea"] == task) & amp["estrategia"].isin(["CC", "FC"])].copy()
    if sub.empty:
        return None
    sub["variante"] = (sub["entrenamiento"] + " / " + sub["router"].fillna("-") + " / " +
                       sub["inferencia"].fillna("-").str.replace(r"@.*", "", regex=True))
    rows = []
    for (m, e, v), g in sub.groupby(["modelo", "estrategia", "variante"]):
        r = best_row(g, task)
        rows.append({"modelo": m, "estrategia": e, "variante": v, f"val_{key}": r[f"val_{key}"],
                     f"test_{key}": r[f"test_{key}"], "K": r["K"]})
    return pd.DataFrame(rows)


def regenerate(run):
    amp_dir = os.path.join(run, "ampliaciones")
    amp = load_log(os.path.join(amp_dir, "resultados.jsonl"))
    amp.drop(columns=["fam"]).to_csv(os.path.join(amp_dir, "todas_las_configuraciones.csv"), index=False)

    path = os.path.join(amp_dir, "resumen_mejores.csv")
    old = pd.read_csv(path)
    ref = old[old["origen"] == "referencia"].copy()
    ref["config"] = "original pipeline"
    new = pd.concat([ref, extension_rows(amp)], ignore_index=True)
    new = new[[c for c in old.columns if c in new.columns] + [c for c in new.columns if c not in old.columns]]
    new.to_csv(path, index=False)

    for task in SELECTION_KEY:
        z = zone_variants(amp, task)
        if z is not None and os.path.exists(os.path.join(amp_dir, f"variantes_zona_{task}.csv")):
            z.to_csv(os.path.join(amp_dir, f"variantes_zona_{task}.csv"), index=False)
    return len(amp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    for run in sorted(glob.glob(os.path.join(args.results, "*", "pipeline_integrado", "*", ""))):
        if os.path.exists(os.path.join(run, "ampliaciones", "resultados.jsonl")):
            print(f"{run}: {regenerate(run)} configurations")


if __name__ == "__main__":
    main()
