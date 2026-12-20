"""Combine the per-dataset CSVs of revision 3 and build the comparison tables.
Usage: python combinar_rev3.py <elcano resumen folder> <folder with revision/ and revision2/> <output folder>
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

src, base, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)


def junta(nombre):
    fs = sorted(glob.glob(os.path.join(src, "por_dataset", "*", nombre)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


# ---------------------------------------------------------------- E1
e1 = junta("bootstrap_locales_d_e.csv")
r2 = pd.read_csv(os.path.join(base, "revision2", "bootstrap_ampliada_locales.csv"))
r2 = r2[r2["comparacion"] == "FC_ampliada-LOCAL-COM"]
r2b = r2[r2["variante_local"] == "b"].set_index(["dataset", "tarea", "modelo"])
chk = e1[e1["variante_local"] == "b"].set_index(["dataset", "tarea", "modelo"])
dif = (chk["estimacion"] - r2b.loc[chk.index, "estimacion"]).abs()
print("E1: b recomputed vs revision 2 b, max |diff| =", float(dif.max()))
e1["b_reproduce_rev2"] = e1.apply(lambda r: bool(dif.loc[(r["dataset"], r["tarea"], r["modelo"])] < 1e-9), axis=1)
# add variants a and c of revision 2 for comparison
r2ac = r2[r2["variante_local"].isin(["a", "c"])][["dataset", "tarea", "modelo", "variante_local", "estimacion", "ic_inf", "ic_sup",
                                                   "excluye_cero", "p_bootstrap", "valor_a", "valor_b", "params_local"]]
r2ac = r2ac.assign(comparacion="FC_ampliada-LOCAL-COM", origen="revision2")
e1 = e1.assign(origen="revision3")
e1_all = pd.concat([e1, r2ac], ignore_index=True)
orden = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
e1_all = e1_all.sort_values(["dataset", "modelo", "tarea", "variante_local"], key=lambda s: s.map(orden) if s.name == "variante_local" else s)
e1_all.to_csv(os.path.join(out, "bootstrap_locales_d_e.csv"), index=False)
junta("rejilla_locales_e.csv").to_csv(os.path.join(out, "rejilla_locales_e.csv"), index=False)

# ---------------------------------------------------------------- E3
lr = junta("lodo_reajustado.csv")
lo = pd.read_csv(os.path.join(base, "revision", "lodo.csv"))
lo["dispositivo_excluido"] = lo["dispositivo_excluido"].astype(str)
lr["dispositivo_excluido"] = lr["dispositivo_excluido"].astype(str)
k = ["dataset", "dispositivo_excluido", "modelo", "estrategia"]
m = lr.merge(lo[k + ["RMSE", "router_acc_test", "cobertura_test"]], on=k, suffixes=("", "_lodo_original"))
m = m.rename(columns={"RMSE": "RMSE_reajustado", "router_acc_test": "router_acc_test_reajustado", "cobertura_test": "cobertura_test_reajustado"})
m["cambio_RMSE_m"] = m["RMSE_reajustado"] - m["RMSE_lodo_original"]
m.to_csv(os.path.join(out, "lodo_reajustado.csv"), index=False)
junta("lodo_router_K.csv").to_csv(os.path.join(out, "lodo_router_K.csv"), index=False)

# ---------------------------------------------------------------- X / E4
junta("semillas_ddof1.csv").to_csv(os.path.join(out, "semillas_ddof1.csv"), index=False)
e4 = pd.read_csv(os.path.join(src, "estabilidad_locales_raw.csv"))
sol = pd.read_csv(os.path.join(src, "solape_e4.csv"))
e4 = e4.merge(sol[["dataset", "semilla_particion", "muestras_extra_por_solape"]], on=["dataset", "semilla_particion"], how="left")
e4.loc[~e4["comparacion"].str.startswith("FC_ampl"), "muestras_extra_por_solape"] = np.nan
chk42 = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(src, "por_dataset", "*", "estabilidad_semilla42_comprobacion.csv"))])
chk42 = chk42.merge(sol[["dataset", "semilla_particion", "muestras_extra_por_solape"]], on=["dataset", "semilla_particion"], how="left")
e4 = pd.concat([chk42.assign(nota="particion de referencia (semilla 42), comprobacion"), e4], ignore_index=True)
e4.loc[~e4["comparacion"].str.startswith("FC_ampl"), "muestras_extra_por_solape"] = np.nan
e4.sort_values(["dataset", "comparacion", "variante_local", "semilla_particion"]).to_csv(os.path.join(out, "estabilidad_locales.csv"), index=False)

tiempos = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in glob.glob(os.path.join(src, "por_dataset", "*", "tiempos.json"))}
json.dump(tiempos, open(os.path.join(out, "tiempos.json"), "w"), indent=2)
print("done")
