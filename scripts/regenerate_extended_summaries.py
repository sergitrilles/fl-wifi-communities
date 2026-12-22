"""Rebuild the section 20 summary tables of a run from its results log (extended/results.jsonl).

The notebooks write these tables in section 20. When section 21 later adds configurations to the log (for
instance the reference-equivalent ones), the tables written before are out of date. This script applies the
same selection rules as the notebooks (last log line per key, seed 42, best validation metric) to the complete
log and rewrites:

    extended/all_configs.csv
    extended/summary_best.csv           (reference rows are kept, extension rows are recomputed)
    extended/variants_zone_<task>.csv

Usage:
    python scripts/regenerate_extended_summaries.py --results results
"""
import argparse
import glob
import json
import os

import pandas as pd

RANDOM_SEED = 42
SELECTION_KEY = {"coordinates": ("RMSE", "minimize"), "floor": ("FDR", "maximize")}


def load_log(path):
    reg = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            reg[r["key"]] = r          # same rule as EXT_REG: the last line of a key wins, first position kept
    return pd.DataFrame([r for r in reg.values() if r.get("kind") != "HP" and "model" in r])


def best_row(sub, task):
    key, direction = SELECTION_KEY[task]
    sub = sub.dropna(subset=[f"val_{key}"])
    if sub.empty:
        return None
    i = sub[f"val_{key}"].idxmin() if direction == "minimize" else sub[f"val_{key}"].idxmax()
    return sub.loc[i]


def final_selection(ext):
    rows = []
    for (_, task, _), sub in ext.groupby(["model", "task", "strategy"]):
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


def extension_rows(ext):
    base = ext[ext["seed"] == RANDOM_SEED]
    out = []
    for _, r in final_selection(base).iterrows():
        key, _ = SELECTION_KEY[r["task"]]
        cfg = f"{r['family']} | {r['training']}"
        if r["strategy"] in ("CC", "FC"):
            cfg += f" | {r['router']}/{r['inference']}"
        reps = ext[(ext["model"] == r["model"]) & (ext["task"] == r["task"]) & (ext["strategy"] == r["strategy"]) &
                   (ext["family"] == r["family"]) & (ext["training"] == r["training"]) &
                   same(ext["K"], r["K"]) & same(ext["router"], r["router"]) & same(ext["inference"], r["inference"])]
        t = reps[f"test_{key}"]
        out.append({"model": r["model"], "task": r["task"], "strategy": r["strategy"], "origin": "extension",
                    "config": cfg, "K": r["K"], **{c: r[c] for c in r.index if c.startswith(("val_", "test_"))},
                    f"test_{key}_mean_seeds": float(t.mean()), f"test_{key}_sd_seeds": float(t.std(ddof=0)),
                    "n_seeds": int(len(t)), "comm_MB": r.get("comm_MB")})
    return pd.DataFrame(out)


def zone_variants(ext, task):
    key, direction = SELECTION_KEY[task]
    sub = ext[(ext["seed"] == RANDOM_SEED) & (ext["task"] == task) & ext["strategy"].isin(["CC", "FC"])].copy()
    if sub.empty:
        return None
    sub["variant"] = (sub["training"] + " / " + sub["router"].fillna("-") + " / " +
                       sub["inference"].fillna("-").str.replace(r"@.*", "", regex=True))
    rows = []
    for (m, e, v), g in sub.groupby(["model", "strategy", "variant"]):
        r = best_row(g, task)
        rows.append({"model": m, "strategy": e, "variant": v, f"val_{key}": r[f"val_{key}"],
                     f"test_{key}": r[f"test_{key}"], "K": r["K"]})
    return pd.DataFrame(rows)


def regenerate(run):
    ext_dir = os.path.join(run, "extended")
    ext = load_log(os.path.join(ext_dir, "results.jsonl"))
    ext.drop(columns=["fam"]).to_csv(os.path.join(ext_dir, "all_configs.csv"), index=False)

    path = os.path.join(ext_dir, "summary_best.csv")
    old = pd.read_csv(path)
    ref = old[old["origin"] == "reference"].copy()
    ref["config"] = "original pipeline"
    new = pd.concat([ref, extension_rows(ext)], ignore_index=True)
    new = new[[c for c in old.columns if c in new.columns] + [c for c in new.columns if c not in old.columns]]
    new.to_csv(path, index=False)

    for task in SELECTION_KEY:
        z = zone_variants(ext, task)
        if z is not None and os.path.exists(os.path.join(ext_dir, f"variants_zone_{task}.csv")):
            z.to_csv(os.path.join(ext_dir, f"variants_zone_{task}.csv"), index=False)
    return len(ext)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    for run in sorted(glob.glob(os.path.join(args.results, "*", "pipeline", "*", ""))):
        if os.path.exists(os.path.join(run, "extended", "results.jsonl")):
            print(f"{run}: {regenerate(run)} configurations")


if __name__ == "__main__":
    main()
