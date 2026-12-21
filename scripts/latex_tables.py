"""Write the LaTeX rows of Tables II to VI from the output of collect_results.py.

An asterisk means that the 95% bootstrap interval (10000 resamples) excludes zero: CC against CG and FC against FG in
Tables II and III, and the extended against the reference configuration of the same strategy in Table VI.

Usage:
    python scripts/latex_tables.py --tables tables --out tables/paper_tables.tex
"""
import argparse
import os

import pandas as pd

DS = ["TUT", "TUJI", "UJIIndoorLoc", "SODIndoorLoc", "DLULIB"]
NAME = {"TUJI": "TUJI1"}
MODELS = [("knn", "KNN"), ("xgboost", "XGBoost"), ("mlp", "MLP")]
STRATS = ["CG", "FG", "CC", "FC"]
LOCALS = ["LOCAL-DEV", "LOCAL-COM"]


def star(sig, *key):
    return "*" if key in sig.index and sig.loc[key] else ""


def coord_table(m, loc, sig):
    out = []
    for i, ds in enumerate(DS):
        if i:
            out.append("\\midrule")
        for j, (mod, lab) in enumerate(MODELS):
            rows = [m.loc[(ds, "coordenadas", mod, s)] for s in STRATS]
            best = min(round(r.RMSE, 2) for r in rows)
            cells = []
            for s, r in zip(STRATS, rows):
                v = f"{r.RMSE:.2f}"
                if round(r.RMSE, 2) == best:
                    v = f"\\textbf{{{v}}}"
                v += star(sig, "II", ds, "coordenadas", mod, s)
                v += f" / {r.ME:.2f}"
                if s in ("CC", "FC"):
                    v += f" ({int(r.K)})"
                cells.append(v)
            cells += [f"{loc.loc[(ds, 'coordenadas', mod, s)].RMSE:.2f}" for s in LOCALS]
            out.append(f"{NAME.get(ds, ds) if j == 0 else ''} & {lab} & " + " & ".join(cells) + " \\\\")
    return out


def floor_table(m, loc, sig):
    out = []
    for i, ds in enumerate(["TUT", "UJIIndoorLoc", "DLULIB"]):
        if i:
            out.append("\\midrule")
        for j, (mod, lab) in enumerate(MODELS):
            rows = [m.loc[(ds, "planta", mod, s)] for s in STRATS]
            best = max(round(r.FDR * 100, 2) for r in rows)
            cells = []
            for s, r in zip(STRATS, rows):
                v = f"{r.FDR * 100:.2f}"
                if round(r.FDR * 100, 2) == best:
                    v = f"\\textbf{{{v}}}"
                v += star(sig, "III", ds, "planta", mod, s)
                if s in ("CC", "FC"):
                    v += f" ({int(r.K)})"
                cells.append(v)
            cells += [f"{loc.loc[(ds, 'planta', mod, s)].FDR * 100:.2f}" for s in LOCALS]
            out.append(f"{ds if j == 0 else ''} & {lab} & " + " & ".join(cells) + " \\\\")
    return out


def oracle_table(m):
    out = []
    for i, ds in enumerate(DS):
        if i:
            out.append("\\midrule")
        first = True
        for mod, lab, s in [("knn", "KNN", "CC"), ("xgboost", "XGBoost CC", "CC"),
                            ("xgboost", "XGBoost FC", "FC"), ("mlp", "MLP CC", "CC"),
                            ("mlp", "MLP FC", "FC")]:
            r = m.loc[(ds, "coordenadas", mod, s)]
            d = (r.oracle / r.RMSE - 1) * 100
            sign = "$-$" if d < 0 else ""
            out.append(f"{NAME.get(ds, ds) if first else ''} & {lab} & {int(r.K)} & "
                       f"{r.router * 100:.1f} & {r.RMSE:.2f} & {r.oracle:.2f} & {sign}{abs(d):.1f} \\\\")
            first = False
    return out


def comm_table(c):
    """XGBoost and KNN: measured. MLP: analytic (number of parameters, rounds and clients)."""
    c = c[(c.tarea == "coordenadas") & (c.origen == "referencia")]
    out = []
    for ds in DS:
        x = c[c.ds == ds]

        def g(mod, s, col):
            return x[(x.modelo == mod) & (x.estrategia == s)][col].iloc[0]

        raw = x[x.estrategia == "CC"].datos_crudos_centralizados_MB.iloc[0]
        out.append(f"{NAME.get(ds, ds)} & {g('xgboost', 'FG', 'comm_entrenamiento_MB'):.1f} & "
                   f"{g('xgboost', 'FC', 'comm_entrenamiento_MB'):.1f} & "
                   f"{g('mlp', 'FG', 'comm_entrenamiento_MB'):.0f} & "
                   f"{g('mlp', 'FC', 'comm_entrenamiento_MB'):.0f} & "
                   f"{g('knn', 'FG', 'kb_por_consulta'):.1f} & "
                   f"{g('knn', 'FC', 'kb_por_consulta'):.1f} & {raw:.2f} \\\\")
    return out


def extended_table(tables, sig):
    out = []
    for i, ds in enumerate(DS):
        if i:
            out.append("\\midrule")
        s = pd.read_csv(os.path.join(tables, f"stats_{ds}.csv"))
        for j, (mod, lab) in enumerate(MODELS):
            cells = []
            for st in ["FG", "CC", "FC"]:
                r = s[(s.modelo == mod) & (s.tarea == "coordenadas") & (s.estrategia == st)].iloc[0]
                cells.append(f"{r.test_elegida:.2f}{star(sig, 'VI', ds, 'coordenadas', mod, st)}")
            out.append(f"{NAME.get(ds, ds) if j == 0 else ''} & {lab} & " + " & ".join(cells) + " \\\\")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="tables")
    ap.add_argument("--out", default=os.path.join("tables", "paper_tables.tex"))
    args = ap.parse_args()

    m = pd.read_csv(os.path.join(args.tables, "main.csv")).set_index(["ds", "task", "model", "strat"])
    c = pd.read_csv(os.path.join(args.tables, "comm.csv"))
    loc = pd.read_csv(os.path.join(args.tables, "local.csv")).set_index(["ds", "task", "model", "strat"])
    sig = pd.read_csv(os.path.join(args.tables, "significance.csv"))
    sig = sig.set_index(["table", "ds", "task", "model", "strat"]).asterisco_10000

    parts = [("Table II: coordinates (RMSE / ME, K; RMSE of the local baselines)", coord_table(m, loc, sig)),
             ("Table III: floor detection rate (%)", floor_table(m, loc, sig)),
             ("Table IV: routing vs. oracle assignment", oracle_table(m)),
             ("Table V: communication (XGBoost FG, FC and MLP FG, FC in MB; KNN FG, FC in KB per query; raw data in MB)",
              comm_table(c)),
             ("Table VI: validation-selected (extended) configuration, FG, CC and FC", extended_table(args.tables, sig))]
    with open(args.out, "w", encoding="utf-8") as f:
        for title, rows in parts:
            f.write(f"% {title}\n" + "\n".join(rows) + "\n\n")
    print("written", args.out)


if __name__ == "__main__":
    main()
