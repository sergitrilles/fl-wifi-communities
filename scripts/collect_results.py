"""Gather the per-dataset outputs of the notebooks into the tables used in the paper.

The local baselines, the measured communication and the asterisks (10000 resamples) come from the additional analyses in
revision/results.

Usage:
    python scripts/collect_results.py --results results --revision revision/results --out tables
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

DATASETS = {"TUT": "TUT", "TUJI": "TUJI1", "UJIIndoorLoc": "UJIIndoorLoc",
            "SODIndoorLoc": "SODIndoorLoc", "DLULIB": "DLULIB"}
SINGLE_FLOOR = ("TUJI", "SODIndoorLoc")


def run_dir(results, name):
    found = glob.glob(os.path.join(results, name, "pipeline_integrado", "*", ""))
    if len(found) != 1:
        raise RuntimeError(f"expected one run folder for {name}, found {len(found)}")
    return found[0]


def local_baselines(revision):
    """Test metrics of LOCAL-DEV and LOCAL-COM at the reference K. XGBoost uses min_child_weight = 1."""
    a = pd.read_csv(os.path.join(revision, "revision", "lineas_base.csv"))
    a = a[a.linea_base.isin(["B1_LOCAL_DEV", "B2_LOCAL_COM"]) & (a.modelo != "xgboost")]
    b = pd.read_csv(os.path.join(revision, "revision", "lineas_base_xgb_mcw1.csv"))
    b = b.assign(linea_base=b.linea_base.str.replace("_mcw1", "", regex=False))
    t = pd.concat([a, b], ignore_index=True)
    t = t[t.split == "test"]
    t = t.assign(strat=t.linea_base.map({"B1_LOCAL_DEV": "LOCAL-DEV", "B2_LOCAL_COM": "LOCAL-COM"}))
    t = t.rename(columns={"dataset": "ds", "tarea": "task", "modelo": "model"})
    return t[["ds", "task", "model", "strat", "K", "RMSE", "ME", "FDR"]]


def measured_communication(comm, revision):
    """Replace the estimated traffic by the measured one where it exists.

    XGBoost (reference FG and FC): size of the serialised boosters over all the cycles.
    KNN (FG and FC): mean KB per query with the clients and candidates that actually take part.
    The rest (MLP, extended XGBoost) keeps the analytic value. `source` says which one each row has, and the columns
    *_formula keep the analytic values of the notebooks.
    """
    comm = comm.reset_index(drop=True)
    comm["comm_entrenamiento_MB_formula"] = comm.comm_entrenamiento_MB
    comm["kb_por_consulta_formula"] = comm.kb_por_consulta
    comm["source"] = "analytic"
    r = pd.read_csv(os.path.join(revision, "revision2", "comunicacion_real.csv"))
    knn, xgb = r[r.bloque == "knn_consulta"], r[r.bloque == "xgb_ciclico"]
    conjunto = {"referencia": "referencia", "elegida": "ampliada"}
    for i, c in comm.iterrows():
        if c.estrategia not in ("FG", "FC"):
            continue
        if c.modelo == "knn":
            x = knn[(knn.dataset == c.ds) & (knn.tarea == c.tarea) & (knn.estrategia == c.estrategia) &
                    (knn.conjunto == conjunto[c.origen])]
            col, new = "kb_por_consulta", "KB_consulta_real_media"
        elif c.modelo == "xgboost" and c.origen == "referencia":
            x = xgb[(xgb.dataset == c.ds) & (xgb.tarea == c.tarea) & (xgb.estrategia == c.estrategia) &
                    np.isclose(xgb.MB_actual_formula, c.comm_entrenamiento_MB)]
            col, new = "comm_entrenamiento_MB", "MB_real_todos_ciclos"
        else:
            continue
        v = x[new].unique()
        if len(v) != 1:
            raise RuntimeError(f"{c.ds} {c.tarea} {c.modelo} {c.estrategia} {c.origen}: {len(v)} measured values")
        comm.loc[i, [col, "source"]] = [v[0], "measured"]
    return comm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--revision", default=os.path.join("revision", "results"))
    ap.add_argument("--out", default="tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    main_rows, val_rows, ksweep, comm, routers = [], [], [], [], []
    for ds, folder in DATASETS.items():
        p = run_dir(args.results, folder)

        # test metrics of the K selected on validation
        for task in ("coordenadas", "planta"):
            f = os.path.join(p, "summary", f"extendida_{task}_test.csv")
            if not os.path.exists(f) or (task == "planta" and ds in SINGLE_FLOOR):
                continue
            for _, r in pd.read_csv(f).iterrows():
                row = dict(ds=ds, task=task, model=r.modelo, strat=r.estrategia, K=r.K,
                           clients=r.n_clientes, round=r.mejor_ronda, ntrmin=float(r.n_train_min),
                           router=r.Router_acc, tfit=r.t_fit_s, tpred=r.t_pred_ms)
                if task == "coordenadas":
                    row.update(RMSE=r.RMSE, ME=r.ME, MED=r.Mediana, P75=r.P75, P95=r.P95,
                               oracle=r.RMSE_ruteo_oraculo, FDR=np.nan)
                else:
                    row.update(RMSE=np.nan, ME=np.nan, MED=np.nan, P75=np.nan, P95=np.nan,
                               oracle=r.FDR_ruteo_oraculo, FDR=r.FDR)
                main_rows.append(row)

        v = pd.read_csv(os.path.join(p, "summary", "tabla_resumen_val.csv"))
        for _, r in v.iterrows():
            val_rows.append(dict(ds=ds, model=r.Modelo, strat=r.Estrategia,
                                 valRMSE=r.get("RMSE", np.nan), valFDR=r.get("FDR", np.nan),
                                 Ks=r.get("Kcoord/Kplanta", np.nan)))

        # validation metric for every K (Fig. K effect)
        t = pd.read_csv(os.path.join(p, "summary", "todas_las_ejecuciones.csv"))
        t = t[t.split == "val"].copy()
        t["K"] = t.K.fillna(0).astype(int)
        for _, r in t.iterrows():
            ksweep.append(dict(ds=ds, model=r.modelo, task=r.tarea, strat=r.estrategia, K=r.K,
                               val=r.RMSE if r.tarea == "coordenadas" else r.FDR,
                               racc=r.Router_acc))

        c = pd.read_csv(os.path.join(p, "publicacion", "comunicacion.csv"))
        comm.append(c.assign(ds=ds))
        rk = pd.read_csv(os.path.join(p, "summary", "router_por_K.csv"))
        routers.append(rk.assign(ds=ds))

        s = pd.read_csv(os.path.join(p, "publicacion", "estadistica_por_combinacion.csv"))
        # its intervals use 2000 resamples; the ones of the paper (10000) go to significance.csv
        cols = ["modelo", "tarea", "estrategia", "test_ref", "test_elegida", "mejora_rel_%",
                "test_ref_media_semillas", "test_ref_sd_semillas",
                "test_elegida_media_semillas", "test_elegida_sd_semillas", "reproduce_val"]
        s[cols].assign(ds=ds).to_csv(os.path.join(args.out, f"stats_{ds}.csv"), index=False)

    pd.DataFrame(main_rows).to_csv(os.path.join(args.out, "main.csv"), index=False)
    pd.DataFrame(val_rows).to_csv(os.path.join(args.out, "val.csv"), index=False)
    pd.DataFrame(ksweep).to_csv(os.path.join(args.out, "ksweep.csv"), index=False)
    local_baselines(args.revision).to_csv(os.path.join(args.out, "local.csv"), index=False)
    t = pd.read_csv(os.path.join(args.revision, "revision3", "tablas_10000.csv"))
    t = t[t.tabla.isin(["II", "III", "VI"])]
    t = t.assign(strat=t.celda.str[:2]).rename(columns={"tabla": "table", "dataset": "ds", "tarea": "task", "modelo": "model"})
    t[["table", "ds", "task", "model", "strat", "comparacion", "estimacion", "ic_inf", "ic_sup", "p_bootstrap",
       "asterisco_10000"]].to_csv(os.path.join(args.out, "significance.csv"), index=False)
    measured_communication(pd.concat(comm), args.revision).to_csv(os.path.join(args.out, "comm.csv"), index=False)
    pd.concat(routers).to_csv(os.path.join(args.out, "routers.csv"), index=False)
    print("tables written to", args.out)


if __name__ == "__main__":
    main()
