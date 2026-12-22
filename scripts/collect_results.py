"""Gather the per-dataset outputs of the notebooks into the tables used in the paper.

The local baselines, the measured communication and the asterisks (10000 resamples) come from the additional analyses in
analyses/results.

Usage:
    python scripts/collect_results.py --results results --analyses analyses/results --out tables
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
    found = glob.glob(os.path.join(results, name, "pipeline", "*", ""))
    if len(found) != 1:
        raise RuntimeError(f"expected one run folder for {name}, found {len(found)}")
    return found[0]


def local_baselines(analyses):
    """Test metrics of LOCAL-DEV and LOCAL-COM at the reference K. XGBoost uses min_child_weight = 1."""
    a = pd.read_csv(os.path.join(analyses, "sec22", "baselines.csv"))
    a = a[a.baseline.isin(["B1_LOCAL_DEV", "B2_LOCAL_COM"]) & (a.model != "xgboost")]
    b = pd.read_csv(os.path.join(analyses, "sec22", "baselines_xgb_mcw1.csv"))
    b = b.assign(baseline=b.baseline.str.replace("_mcw1", "", regex=False))
    t = pd.concat([a, b], ignore_index=True)
    t = t[t.split == "test"]
    t = t.assign(strat=t.baseline.map({"B1_LOCAL_DEV": "LOCAL-DEV", "B2_LOCAL_COM": "LOCAL-COM"}))
    t = t.rename(columns={"dataset": "ds", "task": "task", "model": "model"})
    return t[["ds", "task", "model", "strat", "K", "RMSE", "ME", "FDR"]]


def measured_communication(comm, analyses):
    """Replace the estimated traffic by the measured one where it exists.

    XGBoost (reference FG and FC): size of the serialised boosters over all the cycles.
    KNN (FG and FC): mean KB per query with the clients and candidates that actually take part.
    The rest (MLP, extended XGBoost) keeps the analytic value. `source` says which one each row has, and the columns
    *_formula keep the analytic values of the notebooks.
    """
    comm = comm.reset_index(drop=True)
    comm["comm_training_MB_formula"] = comm.comm_training_MB
    comm["kb_per_query_formula"] = comm.kb_per_query
    comm["source"] = "analytic"
    r = pd.read_csv(os.path.join(analyses, "sec23", "communication_real.csv"))
    knn, xgb = r[r.block == "knn_query"], r[r.block == "xgb_cyclic"]
    set_of = {"reference": "reference", "selected": "extended"}
    for i, c in comm.iterrows():
        if c.strategy not in ("FG", "FC"):
            continue
        if c.model == "knn":
            x = knn[(knn.dataset == c.ds) & (knn.task == c.task) & (knn.strategy == c.strategy) &
                    (knn.config_set == set_of[c.origin])]
            col, new = "kb_per_query", "KB_query_real_mean"
        elif c.model == "xgboost" and c.origin == "reference":
            x = xgb[(xgb.dataset == c.ds) & (xgb.task == c.task) & (xgb.strategy == c.strategy) &
                    np.isclose(xgb.MB_actual_formula, c.comm_training_MB)]
            col, new = "comm_training_MB", "MB_real_all_cycles"
        else:
            continue
        v = x[new].unique()
        if len(v) != 1:
            raise RuntimeError(f"{c.ds} {c.task} {c.model} {c.strategy} {c.origin}: {len(v)} measured values")
        comm.loc[i, [col, "source"]] = [v[0], "measured"]
    return comm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--analyses", default=os.path.join("analyses", "results"))
    ap.add_argument("--out", default="tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    main_rows, val_rows, ksweep, comm, routers = [], [], [], [], []
    for ds, folder in DATASETS.items():
        p = run_dir(args.results, folder)

        # test metrics of the K selected on validation
        for task in ("coordinates", "floor"):
            f = os.path.join(p, "summary", f"extended_{task}_test.csv")
            if not os.path.exists(f) or (task == "floor" and ds in SINGLE_FLOOR):
                continue
            for _, r in pd.read_csv(f).iterrows():
                row = dict(ds=ds, task=task, model=r.model, strat=r.strategy, K=r.K,
                           clients=r.n_clients, round=r.best_round, ntrmin=float(r.n_train_min),
                           router=r.Router_acc, tfit=r.t_fit_s, tpred=r.t_pred_ms)
                if task == "coordinates":
                    row.update(RMSE=r.RMSE, ME=r.ME, MED=r.Median, P75=r.P75, P95=r.P95,
                               oracle=r.RMSE_routing_oracle, FDR=np.nan)
                else:
                    row.update(RMSE=np.nan, ME=np.nan, MED=np.nan, P75=np.nan, P95=np.nan,
                               oracle=r.FDR_routing_oracle, FDR=r.FDR)
                main_rows.append(row)

        v = pd.read_csv(os.path.join(p, "summary", "summary_table_val.csv"))
        for _, r in v.iterrows():
            val_rows.append(dict(ds=ds, model=r.Model, strat=r.Strategy,
                                 valRMSE=r.get("RMSE", np.nan), valFDR=r.get("FDR", np.nan),
                                 Ks=r.get("Kcoord/Kfloor", np.nan)))

        # validation metric for every K (Fig. K effect)
        t = pd.read_csv(os.path.join(p, "summary", "all_runs.csv"))
        t = t[t.split == "val"].copy()
        t["K"] = t.K.fillna(0).astype(int)
        for _, r in t.iterrows():
            ksweep.append(dict(ds=ds, model=r.model, task=r.task, strat=r.strategy, K=r.K,
                               val=r.RMSE if r.task == "coordinates" else r.FDR,
                               racc=r.Router_acc))

        c = pd.read_csv(os.path.join(p, "paper", "communication.csv"))
        comm.append(c.assign(ds=ds))
        rk = pd.read_csv(os.path.join(p, "summary", "router_per_K.csv"))
        routers.append(rk.assign(ds=ds))

        s = pd.read_csv(os.path.join(p, "paper", "statistics_per_combination.csv"))
        # its intervals use 2000 resamples; the ones of the paper (10000) go to significance.csv
        cols = ["model", "task", "strategy", "test_ref", "test_selected", "improvement_rel_%",
                "test_ref_mean_seeds", "test_ref_sd_seeds",
                "test_selected_mean_seeds", "test_selected_sd_seeds", "reproduce_val"]
        s[cols].assign(ds=ds).to_csv(os.path.join(args.out, f"stats_{ds}.csv"), index=False)

    pd.DataFrame(main_rows).to_csv(os.path.join(args.out, "main.csv"), index=False)
    pd.DataFrame(val_rows).to_csv(os.path.join(args.out, "val.csv"), index=False)
    pd.DataFrame(ksweep).to_csv(os.path.join(args.out, "ksweep.csv"), index=False)
    local_baselines(args.analyses).to_csv(os.path.join(args.out, "local.csv"), index=False)
    t = pd.read_csv(os.path.join(args.analyses, "sec24", "tables_10000.csv"))
    t = t[t.table.isin(["II", "III", "VI"])]
    t = t.assign(strat=t.cell.str[:2]).rename(columns={"table": "table", "dataset": "ds", "task": "task", "model": "model"})
    t[["table", "ds", "task", "model", "strat", "comparison", "estimate", "ci_low", "ci_high", "p_bootstrap",
       "asterisk_10000"]].to_csv(os.path.join(args.out, "significance.csv"), index=False)
    measured_communication(pd.concat(comm), args.analyses).to_csv(os.path.join(args.out, "comm.csv"), index=False)
    pd.concat(routers).to_csv(os.path.join(args.out, "routers.csv"), index=False)
    print("tables written to", args.out)


if __name__ == "__main__":
    main()
