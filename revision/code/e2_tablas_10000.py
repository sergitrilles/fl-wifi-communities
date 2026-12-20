"""E2: every contrast that the article marks with an asterisk or counts (Tables II, III, VI and supplement S1-S4)
with 10000 resamples, next to its 2000-resample version.

Inputs (all paired bootstraps by test reference position, seed 42):
  revision/bootstrap_estrategias.csv            2000 resamples, strategies and LOCAL baselines (reference + extended)
  revision/bootstrap_lineas_base_xgb_mcw1.csv    2000 resamples, XGBoost LOCAL baselines with min_child_weight = 1
  revision2/bootstrap_10000.csv                  10000 resamples, the same contrasts (and the mcw1 ones)
  revision2/bootstrap_ampliada_vs_referencia.csv 10000 resamples, extended - reference of the same strategy, with the
                                                 2000-resample values of estadistica_por_combinacion.csv (*_pub2000)
Outputs: tablas_10000.csv, cambios_2000_a_10000.csv
Usage: python e2_tablas_10000.py <folder with revision/ and revision2/> <output folder>
"""
import os
import sys

import numpy as np
import pandas as pd

base, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
K = ["dataset", "tarea", "modelo", "comparacion", "conjunto"]

b2 = pd.concat([pd.read_csv(os.path.join(base, "revision", "bootstrap_estrategias.csv")),
                pd.read_csv(os.path.join(base, "revision", "bootstrap_lineas_base_xgb_mcw1.csv"))], ignore_index=True)
b10 = pd.read_csv(os.path.join(base, "revision2", "bootstrap_10000.csv"))
m = b10.merge(b2[K + ["estimacion", "ic_inf", "ic_sup", "excluye_cero"]], on=K, how="left", suffixes=("", "_2000"))
assert m["estimacion_2000"].notna().all(), "contrast without its 2000-resample version"
assert np.allclose(m["estimacion"], m["estimacion_2000"], atol=1e-9), "point estimates differ"

av = pd.read_csv(os.path.join(base, "revision2", "bootstrap_ampliada_vs_referencia.csv"))
av = av.rename(columns={"ic_inf_pub2000": "ic_inf_2000", "ic_sup_pub2000": "ic_sup_2000", "estimacion_pub2000": "estimacion_2000",
                        "p_bootstrap_pub2000": "p_bootstrap_2000"})
av["excluye_cero_2000"] = (av["ic_inf_2000"] > 0) | (av["ic_sup_2000"] < 0)
av["conjunto"] = "ampliada_vs_referencia"
assert np.allclose(av["estimacion"], av["estimacion_2000"], atol=1e-9)

todos = pd.concat([m, av[K + ["estrategia", "unidad", "estimacion", "ic_inf", "ic_sup", "excluye_cero", "p_bootstrap",
                              "estimacion_2000", "ic_inf_2000", "ic_sup_2000", "excluye_cero_2000", "p_bootstrap_2000", "config_elegida"]]],
                  ignore_index=True)


def a_favor(r):
    """+1 if the first term of the contrast is better, -1 if worse (only when the CI excludes 0)."""
    if not r["excluye_cero"]:
        return 0
    s = -1 if r["tarea"] == "coordenadas" else 1          # RMSE: lower is better; FDR: higher is better
    return int(np.sign(r["estimacion"]) * s)


# ---------------------------------------------------------------- cells of the article
filas = []


def anadir(tabla, celda, sub):
    for _, r in sub.iterrows():
        filas.append({"tabla": tabla, "celda": celda, **{c: r[c] for c in K}, "unidad": r["unidad"],
                      "estimacion": r["estimacion"], "ic_inf": r["ic_inf"], "ic_sup": r["ic_sup"], "p_bootstrap": r["p_bootstrap"],
                      "asterisco_10000": bool(r["excluye_cero"]), "ic_inf_2000": r["ic_inf_2000"], "ic_sup_2000": r["ic_sup_2000"],
                      "asterisco_2000": bool(r["excluye_cero_2000"]), "cambia": bool(r["excluye_cero"]) != bool(r["excluye_cero_2000"]),
                      "a_favor_primer_termino": a_favor(r)})


ref, amp = todos[todos["conjunto"] == "referencia"], todos[todos["conjunto"] == "ampliada"]
coord, planta = (lambda d: d[d["tarea"] == "coordenadas"]), (lambda d: d[d["tarea"] == "planta"])
# Table II (coordinates) and III (floor): asterisk in CC if CC-CG excludes 0 and in FC if FC-FG excludes 0
for tabla, f in (("II", coord), ("III", planta)):
    anadir(tabla, "CC (CC-CG)", f(ref[ref["comparacion"] == "CC-CG"]))
    anadir(tabla, "FC (FC-FG)", f(ref[ref["comparacion"] == "FC-FG"]))
# Table VI: each extended FG/CC/FC against the reference of the same strategy (coordinates and floor)
for estr in ("FG", "CC", "FC"):
    anadir("VI", f"{estr}_ampl", todos[todos["comparacion"] == f"{estr}_ampl-{estr}_ref"])
# S1: reference versus local baselines (XGBoost with min_child_weight = 1), coordinates and floor
s1 = ref[((ref["modelo"] != "xgboost") & ref["comparacion"].isin(["FG-LOCAL-DEV", "FC-LOCAL-COM"])) |
         ((ref["modelo"] == "xgboost") & ref["comparacion"].isin(["FG-LOCAL-DEV_mcw1", "FC-LOCAL-COM_mcw1"]))]
for c in ("FG-LOCAL-DEV", "FC-LOCAL-COM"):
    anadir("S1", c, s1[s1["comparacion"].str.startswith(c)])
CINCO = ["CC-CG", "FC-FG", "FC-CC", "FG-CG", "I=(FC-FG)-(CC-CG)"]
for c in CINCO:
    anadir("S2", c, coord(ref[ref["comparacion"] == c]))
    anadir("S3", c, planta(ref[ref["comparacion"] == c]))
    anadir("S4", c, coord(amp[amp["comparacion"] == c]))
t = pd.DataFrame(filas)
t.to_csv(os.path.join(out, "tablas_10000.csv"), index=False)

# ---------------------------------------------------------------- every contrast whose classification changes
todos["cambia"] = todos["excluye_cero"].astype(bool) != todos["excluye_cero_2000"].astype(bool)
tab_de = t.groupby(K)["tabla"].apply(lambda s: ",".join(sorted(set(s)))).rename("tablas").reset_index()
c = todos[todos["cambia"]].merge(tab_de, on=K, how="left")
c["tablas"] = c["tablas"].fillna("(no está en el artículo)")
c["direccion"] = np.where(c["excluye_cero"], "pasa a excluir 0 con 10000", "deja de excluir 0 con 10000")
cols = ["tablas", *K, "unidad", "estimacion", "ic_inf_2000", "ic_sup_2000", "ic_inf", "ic_sup", "p_bootstrap", "direccion"]
c[cols].sort_values(["tablas", "conjunto", "comparacion", "dataset", "modelo", "tarea"]).to_csv(
    os.path.join(out, "cambios_2000_a_10000.csv"), index=False)
print(f"tablas_10000.csv: {len(t)} rows; changes: {len(c)} of {len(todos)} contrasts "
      f"({int(t['cambia'].sum())} cells of the article)")
print(t[t["cambia"]][["tabla", "celda", "dataset", "modelo", "tarea", "estimacion", "ic_inf_2000", "ic_sup_2000", "ic_inf", "ic_sup",
                      "asterisco_2000", "asterisco_10000"]].to_string())
