"""Joins the per-dataset revision2 CSVs and applies Holm (alpha 0.05).
Usage: python combinar_holm.py <folder with <dataset>/*.csv> <output folder>"""
import sys, os, glob, json
import numpy as np
import pandas as pd

ent, sal = sys.argv[1], sys.argv[2]
os.makedirs(sal, exist_ok=True)
ALFA = 0.05


def unir(nombre):
    fs = sorted(glob.glob(os.path.join(ent, "*", nombre)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


TAREA_ES = {"coordenadas": "coord", "planta": "planta"}

# ---------------- analysis 2
b = unir("bootstrap_10000.csv")
b["id"] = np.arange(len(b))
fams = []
for (conj, comp, tarea), s in b.groupby(["conjunto", "comparacion", "tarea"]):
    fams.append((f"i|{conj}|{comp}|{TAREA_ES[tarea]}", s))
for tarea, s in b[(b.conjunto == "ampliada") & b.comparacion.isin(["CC-CG", "FC-FG", "FG-CG"])].groupby("tarea"):
    fams.append((f"ii|ampliada|CC-CG+FC-FG+FG-CG|{TAREA_ES[tarea]}", s))
ref4 = ["FC-FG", "CC-CG", "FG-LOCAL-DEV", "FC-LOCAL-COM"]
for tarea, s in b[(b.conjunto == "referencia") & b.comparacion.isin(ref4)].groupby("tarea"):
    fams.append((f"iii|referencia|FC-FG+CC-CG+FG-LOCAL-DEV+FC-LOCAL-COM|{TAREA_ES[tarea]}", s))
# iii with the XGBoost local baselines at min_child_weight = 1
ref4m = ["FC-FG", "CC-CG", "FG-LOCAL-DEV_mcw1", "FC-LOCAL-COM_mcw1"]
sm = b[(b.conjunto == "referencia") & (b.comparacion.isin(ref4m) |
       (b.comparacion.isin(["FG-LOCAL-DEV", "FC-LOCAL-COM"]) & (b.modelo != "xgboost")))]
for tarea, s in sm.groupby("tarea"):
    fams.append((f"iii_mcw1|referencia|FC-FG+CC-CG+FG-LOCAL-DEV+FC-LOCAL-COM (xgb mcw1)|{TAREA_ES[tarea]}", s))

filas = []
for nombre, s in fams:
    s = s.copy()
    s["holm_familia"] = nombre
    s["m_familia"] = len(s)
    s["p_holm"] = holm(s["p_bootstrap"].to_numpy())
    s["significativo_nominal"] = s["p_bootstrap"] < ALFA
    s["significativo_holm"] = s["p_holm"] < ALFA
    filas.append(s)
h = pd.concat(filas, ignore_index=True)
h["coincide_ic_nominal"] = h["significativo_nominal"] == h["excluye_cero"]
h.drop(columns=["id"]).to_csv(os.path.join(sal, "bootstrap_10000_holm.csv"), index=False)
res = h.groupby("holm_familia").agg(m=("p_holm", "size"), nominal=("significativo_nominal", "sum"),
                                    holm=("significativo_holm", "sum"), ic_excluye_cero=("excluye_cero", "sum")).reset_index()
res.to_csv(os.path.join(sal, "bootstrap_10000_holm_resumen.csv"), index=False)
b.drop(columns=["id"]).to_csv(os.path.join(sal, "bootstrap_10000.csv"), index=False)

# ---------------- analysis 1 (Holm per comparison x local variant x task, across datasets and models, as extra info)
a = unir("bootstrap_ampliada_locales.csv")
if len(a):
    a["holm_familia"] = a["comparacion"] + "|" + a["variante_local"] + "|" + a["tarea"].map(TAREA_ES)
    a["p_holm"] = a.groupby("holm_familia")["p_bootstrap"].transform(lambda p: holm(p.to_numpy()))
    a["significativo_holm"] = a["p_holm"] < ALFA
    a.to_csv(os.path.join(sal, "bootstrap_ampliada_locales.csv"), index=False)
for n in ("rejilla_locales_validacion.csv", "comunicacion_knn_real.csv", "comunicacion_xgb_real.csv",
          "lodo_por_dispositivo.csv", "uji_fc_mlp_planta_K3_K4.csv"):
    t = unir(n)
    if len(t):
        t.to_csv(os.path.join(sal, n), index=False)
k, x = unir("comunicacion_knn_real.csv"), unir("comunicacion_xgb_real.csv")
if len(k) and len(x):
    pd.concat([k, x], ignore_index=True).to_csv(os.path.join(sal, "comunicacion_real.csv"), index=False)
tiempos = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in glob.glob(os.path.join(ent, "*", "tiempos.json"))}
json.dump(tiempos, open(os.path.join(sal, "tiempos.json"), "w"), indent=2)
print(res.to_string())
