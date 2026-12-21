"""Revision 2b: Holm for extended-vs-reference (same strategy) and counts behind specific sentences of the paper.
Usage: python recuentos_frases.py <folder with revision2/ and revision3/>
Expects in revision2/: por_dataset/*/bootstrap_ampliada_vs_referencia.csv, and bootstrap_10000.csv and
bootstrap_ampliada_locales.csv already joined by combinar_holm.py. In revision3/: bootstrap_locales_d_e.csv, from
combinar_rev3.py. LOCAL-COM is variant (d): same K, router, inference, threshold and overlap as the extended FC."""
import sys, os, glob
import numpy as np
import pandas as pd

d = os.path.join(sys.argv[1], "revision2")
d3 = os.path.join(sys.argv[1], "revision3")
ALFA = 0.05


def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="stable")
    adj = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def a_favor(df):
    """True when the first term is better: lower RMSE (coordinates) or higher FDR (floor)."""
    return np.where(df["tarea"] == "coordenadas", df["estimacion"] < 0, df["estimacion"] > 0)


# ---------------- 1. extended versus reference of the same strategy
fs = sorted(glob.glob(os.path.join(d, "por_dataset", "*", "bootstrap_ampliada_vs_referencia.csv")))
av = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
av["dif_vs_pub2000"] = av["estimacion"] - av["estimacion_pub2000"]
av["coincide_pub2000"] = np.isclose(av["estimacion"], av["estimacion_pub2000"], atol=1e-9)
av["sig_nominal"] = av["p_bootstrap"] < ALFA
av["sig_nominal_pub2000"] = av["p_bootstrap_pub2000"] < ALFA
av["ic_excluye_cero_pub2000"] = (av["ic_inf_pub2000"] > 0) | (av["ic_sup_pub2000"] < 0)
av["a_favor_ampliada"] = a_favor(av)
av["p_holm_por_estrategia"] = av.groupby(["tarea", "estrategia"])["p_bootstrap"].transform(lambda p: holm(p.to_numpy()))
av["p_holm_todas"] = av.groupby("tarea")["p_bootstrap"].transform(lambda p: holm(p.to_numpy()))
av["sig_holm_por_estrategia"] = av["p_holm_por_estrategia"] < ALFA
av["sig_holm_todas"] = av["p_holm_todas"] < ALFA
av.to_csv(os.path.join(d, "bootstrap_ampliada_vs_referencia.csv"), index=False)

b = pd.read_csv(os.path.join(d, "bootstrap_10000.csv"))
ldev = pd.read_csv(os.path.join(d, "bootstrap_ampliada_locales.csv"))
ldev = ldev[(ldev.comparacion == "FG_ampliada-LOCAL-DEV") & (ldev.variante_local == "a")]
lcom = pd.read_csv(os.path.join(d3, "bootstrap_locales_d_e.csv"))
lcom = lcom[(lcom.comparacion == "FC_ampliada-LOCAL-COM") & (lcom.variante_local == "d")]
loc = pd.concat([ldev, lcom], ignore_index=True).sort_values(["dataset", "modelo", "tarea"], kind="stable")
filas = []


def contar(id_, desc, sub, frase, favor_txt="a favor del primer término (federado / ampliada / CC)"):
    sub = sub.copy()
    sub["p_holm_sub"] = holm(sub["p_bootstrap"].to_numpy())
    fav = a_favor(sub)
    nom, hol = sub["p_bootstrap"] < ALFA, sub["p_holm_sub"] < ALFA
    filas.append({"id": id_, "descripcion": desc, "m": len(sub),
                  "nominal_a_favor": int((nom & fav).sum()), "nominal_en_contra": int((nom & ~fav).sum()),
                  "holm_a_favor": int((hol & fav).sum()), "holm_en_contra": int((hol & ~fav).sum()),
                  "ic_excluye_cero": int(sub["excluye_cero"].sum()), "sentido_a_favor": favor_txt,
                  "frase_articulo": frase,
                  "detalle": "; ".join(f"{r.dataset}/{r.modelo}/{r.comparacion}"
                                       f" {r.estimacion:+.3f} p={r.p_bootstrap:.4f} pH={r.p_holm_sub:.4f}" for r in sub.itertuples())})


# 1. families of the extended-vs-reference table
for tarea, nt in (("coordenadas", "coord"), ("planta", "planta")):
    for estr in ("FG", "CC", "FC"):
        contar(f"1_{estr}_{nt}", f"{estr}_ampl - {estr}_ref, {tarea} (Holm por estrategia)",
               av[(av.tarea == tarea) & (av.estrategia == estr)],
               "2000 remuestreos: 11 (FG), 6 (CC), 9 (FC) significativas en coordenadas" if tarea == "coordenadas" else "",
               "a favor de la ampliada")
    contar(f"1_todas_{nt}", f"FG/CC/FC ampl - ref, {tarea}, todas juntas", av[av.tarea == tarea], "", "a favor de la ampliada")
contar("1_FCampl-FGampl_xgb_mlp", "ampliada FC - FG, coordenadas, XGB y MLP",
       b[(b.conjunto == "ampliada") & (b.comparacion == "FC-FG") & (b.tarea == "coordenadas") & b.modelo.isin(["xgboost", "mlp"])],
       "significativo en 9 de 10", "a favor de FC")
# 2. sentences of the paper
R = b[b.conjunto == "referencia"]
contar("a", "referencia FC - FG, coordenadas, XGB y MLP",
       R[(R.comparacion == "FC-FG") & (R.tarea == "coordenadas") & R.modelo.isin(["xgboost", "mlp"])],
       "8 de 10 mejoras significativas", "a favor de FC")
contar("b", "referencia I=(FC-FG)-(CC-CG), coordenadas, XGB y MLP",
       R[(R.comparacion == "I=(FC-FG)-(CC-CG)") & (R.tarea == "coordenadas") & R.modelo.isin(["xgboost", "mlp"])],
       "negativa y significativa en 7 de 10, positiva en 0", "a favor = I negativa (FC gana más que CC)")
contar("c", "referencia CC - CG, coordenadas, 15",
       R[(R.comparacion == "CC-CG") & (R.tarea == "coordenadas")], "", "a favor = mejora de CC")
sel_loc = lambda t: R[(R.tarea == t) & ((R.modelo == "mlp") & R.comparacion.isin(["FG-LOCAL-DEV", "FC-LOCAL-COM"]) |
                                       (R.modelo == "xgboost") & R.comparacion.isin(["FG-LOCAL-DEV_mcw1", "FC-LOCAL-COM_mcw1"]))]
contar("d", "referencia FG-LOCAL-DEV y FC-LOCAL-COM, coordenadas, XGB (mcw1) y MLP", sel_loc("coordenadas"),
       "ninguna mejora significativa", "a favor del federado")
contar("e", "referencia FG-LOCAL-DEV y FC-LOCAL-COM, planta, XGB (mcw1) y MLP", sel_loc("planta"),
       "federado mejor en 4, peor en 2", "a favor del federado")
contar("f", "referencia KNN FG-LOCAL-DEV, coordenadas",
       R[(R.comparacion == "FG-LOCAL-DEV") & (R.tarea == "coordenadas") & (R.modelo == "knn")],
       "mejor en 3, peor en DLULIB", "a favor del federado")
contar("g", "ampliada vs locales: FG_ampl-LDEV (variante a) y FC_ampl-LCOM (variante d), coordenadas, XGB y MLP",
       loc[(loc.tarea == "coordenadas") & loc.modelo.isin(["xgboost", "mlp"])],
       "", "a favor del federado")
rc = pd.DataFrame(filas)
rc.to_csv(os.path.join(d, "recuentos_frases.csv"), index=False)
pd.set_option("display.width", 250)
print(rc.drop(columns=["detalle"]).to_string())
print("max |estimacion - pub2000|:", float(av["dif_vs_pub2000"].abs().max()))
print(av.groupby(["tarea", "estrategia"])[["ic_excluye_cero_pub2000", "sig_nominal_pub2000", "sig_nominal",
                                           "sig_holm_por_estrategia", "sig_holm_todas"]].sum().to_string())
