"""Quick extras of revision 3.
(i)   SODIndoorLoc KNN coordinates: FC_ampl - FG_ampl (10000 resamples, Holm over its family of 15).
(ii)  fg_capacidad.csv: trees per output at the chosen cycle versus the maximum, per dataset.
(iii) standard deviation across seeds with ddof = 1: cg_semillas.csv (CG) and semillas_ddof1.csv (reference-equivalent
      and chosen extended configurations, from the X part of rev3_cell.py).
Usage: python extras_rev3.py <folder with revision/, revision2/ and revision3/>
"""
import os
import sys

import numpy as np
import pandas as pd

base = sys.argv[1]
out = os.path.join(base, "revision3")

h = pd.read_csv(os.path.join(base, "revision2", "bootstrap_10000_holm.csv"))
x = h[(h["holm_familia"] == "i|ampliada|FC-FG|coord") & (h["dataset"] == "SODIndoorLoc") & (h["modelo"] == "knn")]
x = x[["dataset", "modelo", "tarea", "comparacion", "conjunto", "estimacion", "ic_inf", "ic_sup", "p_bootstrap", "m_familia",
       "p_holm", "significativo_holm", "valor_a", "valor_b"]].assign(contraste="FC_ampl-FG_ampl")
x.to_csv(os.path.join(out, "extra_i_sod_knn_fc_fg_ampliada.csv"), index=False)

f = pd.read_csv(os.path.join(base, "revision", "fg_capacidad.csv"))
f = f[f["modelo"] == "xgboost"].copy()
f["local_rounds"] = f["config"].str.extract(r"local_rounds=(\d+)").astype(int)
f["n_clientes"] = (f["arboles_por_salida_max"] / (f["rondas_o_ciclos"] * f["local_rounds"])).round().astype(int)
f["arboles_por_salida_ciclo_elegido"] = f["mejor_ciclo"] * f["n_clientes"] * f["local_rounds"]
f["fraccion_del_maximo_%"] = 100 * f["arboles_por_salida_ciclo_elegido"] / f["arboles_por_salida_max"]
f["arboles_por_salida_ciclo_elegido_ref"] = f["mejor_ciclo_ref"] * f["n_clientes"] * f["local_rounds"]
f[["dataset", "tarea", "config", "n_clientes", "local_rounds", "rondas_o_ciclos", "mejor_ciclo", "arboles_por_salida_ciclo_elegido",
   "arboles_por_salida_max", "arboles_CG", "fraccion_del_maximo_%", "ciclos_ref", "mejor_ciclo_ref",
   "arboles_por_salida_ciclo_elegido_ref", "arboles_por_salida_ref"]].to_csv(os.path.join(out, "extra_ii_fg_capacidad_arboles.csv"), index=False)

c = pd.read_csv(os.path.join(base, "revision", "cg_semillas.csv"))
c = c[c["split"] == "test"].copy()
c["valor"] = np.where(c["tarea"] == "coordenadas", c["RMSE"], c["FDR"])
g = c.groupby(["dataset", "modelo", "tarea"])["valor"]
cg = pd.DataFrame({"n_semillas": g.size(), "semillas": c.groupby(["dataset", "modelo", "tarea"])["semilla"].apply(lambda s: str(sorted(s))),
                   "test_media": g.mean(), "sd_ddof0": g.std(ddof=0), "sd_ddof1": g.std(ddof=1)}).reset_index()
cg.insert(3, "estrategia", "CG")
cg.insert(4, "origen", "cg_semillas (seccion 22, D1)")
s = pd.read_csv(os.path.join(out, "semillas_ddof1.csv"))
tod = pd.concat([cg, s], ignore_index=True)
tod["motivo_menos_de_3"] = ""
menos = tod["n_semillas"] < 3
tod.loc[menos & (tod["modelo"] == "knn"), "motivo_menos_de_3"] = "KNN es determinista: no se repite con otras semillas"
tod.to_csv(os.path.join(out, "extra_iii_semillas_ddof1.csv"), index=False)
print(x.to_string())
print(f.to_string())
print(tod[tod["modelo"] != "knn"].to_string())
