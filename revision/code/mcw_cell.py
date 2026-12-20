# B1/B2 with XGBoost and min_child_weight = 1 (the CG value is tuned on the full train set and blocks splits on small local sets)
filas_v, base_v = [], {}
for tarea in TAREAS:
    p = dict(MEJORES[("xgboost", tarea)]["params"], min_child_weight=1)
    loc = {c: crear_modelo("xgboost", tarea, p).fit(XS["train"][CLIENTE_TRAIN == c], Y[tarea]["train"][CLIENTE_TRAIN == c]) for c in CLIENTES}
    k = k_ref("xgboost", tarea, "FC"); rt = obtener_router(k); lab = CL_TRUE[k][idx["train"]]
    mcd = {}
    for cc in range(k):
        for c in CLIENTES:
            sel = (lab == cc) & (CLIENTE_TRAIN == c)
            if sel.sum() >= MIN_MUESTRAS_CLUSTER:
                mcd[(cc, c)] = crear_modelo("xgboost", tarea, p).fit(XS["train"][sel], Y[tarea]["train"][sel])
    for s in ("val", "test"):
        pr = np.zeros((len(XS[s]), 2)) if tarea == "coordenadas" else np.zeros(len(XS[s]), dtype=int)
        for c in CLIENTES:
            sel = DEV[s] == c
            if sel.any():
                pr[sel] = loc[c].predict(XS[s][sel])
        filas_v.append({"linea_base": "B1_LOCAL_DEV_mcw1", "modelo": "xgboost", "tarea": tarea, "K": None, "split": s, **metricas_rev(tarea, s, pr)})
        prc = np.array(pr, copy=True)
        for (cc, c), mm in mcd.items():
            sel = (rt[s] == cc) & (DEV[s] == c)
            if sel.any():
                prc[sel] = mm.predict(XS[s][sel])
        filas_v.append({"linea_base": "B2_LOCAL_COM_mcw1", "modelo": "xgboost", "tarea": tarea, "K": k, "split": s, **metricas_rev(tarea, s, prc)})
        if s == "test":
            base_v[(tarea, "LOCAL-DEV")], base_v[(tarea, "LOCAL-COM")] = pr, prc
guardar_rev(filas_v, "lineas_base_xgb_mcw1.csv")
# bootstrap FC-LOCAL-COM and FG-LOCAL-DEV with these baselines (same resamples as block A)
_, inv = np.unique(GRUPO["test"], return_inverse=True)
G_n = inv.max() + 1
W = np.random.default_rng(REV_SEMILLA_BOOT).multinomial(G_n, np.full(G_n, 1 / G_n), size=REV_B).astype(float)
nn_w = W @ np.bincount(inv, minlength=G_n).astype(float)
def remuestreo(tarea, pred):
    e = errores(tarea, "test", pred)
    if tarea == "coordenadas":
        return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W @ np.bincount(inv, e ** 2, minlength=G_n)) / nn_w)
    return float(np.mean(e)), (W @ np.bincount(inv, e, minlength=G_n)) / nn_w
fa = []
for tarea in TAREAS:
    esc = 1.0 if tarea == "coordenadas" else 100.0
    for nombre, estr, b in (("FC-LOCAL-COM_mcw1", "FC", "LOCAL-COM"), ("FG-LOCAL-DEV_mcw1", "FG", "LOCAL-DEV")):
        A_, B_ = remuestreo(tarea, PRED[("xgboost", tarea, estr, "referencia")][1]), remuestreo(tarea, base_v[(tarea, b)])
        d = (A_[1] - B_[1]) * esc
        lo, hi = np.percentile(d, [2.5, 97.5])
        fa.append({"tarea": tarea, "modelo": "xgboost", "comparacion": nombre, "conjunto": "referencia",
                   "unidad": "m" if tarea == "coordenadas" else "puntos FDR", "estimacion": (A_[0] - B_[0]) * esc,
                   "ic_inf": lo, "ic_sup": hi, "excluye_cero": bool(lo > 0 or hi < 0), "valor_a": A_[0], "valor_b": B_[0]})
guardar_rev(fa, "bootstrap_lineas_base_xgb_mcw1.csv")
