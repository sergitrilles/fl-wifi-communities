"""Gather the per-dataset outputs of the notebooks into the tables used in the paper.

Usage:
    python scripts/collect_results.py --results results --out tables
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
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
        cols = ["modelo", "tarea", "estrategia", "test_ref", "test_elegida", "mejora_rel_%",
                "IC95_inf", "IC95_sup", "p_bootstrap", "p_pareada",
                "test_ref_media_semillas", "test_ref_sd_semillas",
                "test_elegida_media_semillas", "test_elegida_sd_semillas", "reproduce_val"]
        s[cols].assign(ds=ds).to_csv(os.path.join(args.out, f"stats_{ds}.csv"), index=False)

    pd.DataFrame(main_rows).to_csv(os.path.join(args.out, "main.csv"), index=False)
    pd.DataFrame(val_rows).to_csv(os.path.join(args.out, "val.csv"), index=False)
    pd.DataFrame(ksweep).to_csv(os.path.join(args.out, "ksweep.csv"), index=False)
    pd.concat(comm).to_csv(os.path.join(args.out, "comm.csv"), index=False)
    pd.concat(routers).to_csv(os.path.join(args.out, "routers.csv"), index=False)
    print("tables written to", args.out)


if __name__ == "__main__":
    main()
