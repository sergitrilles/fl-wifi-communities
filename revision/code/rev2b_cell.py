# ============================
# 23b. REVISION 2b: extended configuration (Table VI, chosen on validation) versus the reference of the SAME strategy
# ============================
# Runs after the section 22 setup cell (PRED). Paired bootstrap by test reference position, 10000 resamples, seed 42.
REV2_DIR = os.path.join(directorio_resultados, "revision2")
os.makedirs(REV2_DIR, exist_ok=True)
REV2_B = 10000
_, INV2 = np.unique(GRUPO["test"], return_inverse=True)
G2 = INV2.max() + 1
W2 = np.random.default_rng(REV_SEMILLA_BOOT).multinomial(G2, np.full(G2, 1 / G2), size=REV2_B).astype(float)
NN2 = W2 @ np.bincount(INV2, minlength=G2).astype(float)


def remuestreo2(tarea, pred):
    e = errores(tarea, "test", pred)
    if tarea == "coordenadas":
        return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W2 @ np.bincount(INV2, e ** 2, minlength=G2)) / NN2)
    return float(np.mean(e)), (W2 @ np.bincount(INV2, e, minlength=G2)) / NN2


pub_est2 = pd.read_csv(os.path.join(dir_pub, "estadistica_por_combinacion.csv"))
filas = []
for modelo in MODELOS:
    for tarea in TAREAS:
        esc = 1.0 if tarea == "coordenadas" else 100.0
        for estr in ("FG", "CC", "FC"):
            A = remuestreo2(tarea, PRED[(modelo, tarea, estr, "ampliada")][1])
            R = remuestreo2(tarea, PRED[(modelo, tarea, estr, "referencia")][1])
            d = (A[1] - R[1]) * esc
            lo, hi = np.percentile(d, [2.5, 97.5])
            pe = pub_est2[(pub_est2["modelo"] == modelo) & (pub_est2["tarea"] == tarea) & (pub_est2["estrategia"] == estr)]
            filas.append({"tarea": tarea, "modelo": modelo, "estrategia": estr, "comparacion": f"{estr}_ampl-{estr}_ref",
                          "unidad": "m" if tarea == "coordenadas" else "puntos FDR",
                          "estimacion": (A[0] - R[0]) * esc, "ic_inf": lo, "ic_sup": hi, "excluye_cero": bool(lo > 0 or hi < 0),
                          "p_bootstrap": float(min(1.0, max(1.0 / REV2_B, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))),
                          "valor_ampliada": A[0], "valor_referencia": R[0],
                          "estimacion_pub2000": float(pe["dif_test"].iloc[0]) * esc if len(pe) else np.nan,
                          "ic_inf_pub2000": float(pe["IC95_inf"].iloc[0]) * esc if len(pe) else np.nan,
                          "ic_sup_pub2000": float(pe["IC95_sup"].iloc[0]) * esc if len(pe) else np.nan,
                          "p_bootstrap_pub2000": float(pe["p_bootstrap"].iloc[0]) if len(pe) else np.nan,
                          "config_elegida": pe["config_elegida"].iloc[0] if len(pe) else None})
t = pd.DataFrame(filas)
t.insert(0, "dataset", PUB_DATASET)
t.to_csv(os.path.join(REV2_DIR, "bootstrap_ampliada_vs_referencia.csv"), index=False)
print(t[["modelo", "tarea", "estrategia", "estimacion", "estimacion_pub2000", "ic_inf", "ic_sup", "p_bootstrap"]].to_string())
