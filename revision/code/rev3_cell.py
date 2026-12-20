# ============================
# 24. REVISION 3 (runs after the setup cell of section 22: PRED, amp_rev, DEV, helpers)
# ============================
# E1: LOCAL-COM variants d (same K/router/inference/tau as the extended FC AND the same overlap delta for the
#     training communities) and e (d + own hyperparameter search on validation, grid of variant c plus the
#     layers/lr (or k/p/weights) of the extended FC). Bootstrap FC_ampl - LOCAL-COM_{b,d,e}, 10000 resamples.
# E3: leave-one-device-out with the RSSI standardization and the K-means communities refitted without the
#     excluded device (TUJI, TUT; coordinates); router accuracy for TUJI device 5 at K = 2, 4, 7.
# X:  seeds of the reference and extended configurations (sd with ddof=1) and the families chosen (for E4).
import time as _t
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
REV3_DIR = os.path.join(directorio_resultados, "revision3")
os.makedirs(REV3_DIR, exist_ok=True)
REV3_B = 10000
REV3_PARTES = os.environ.get("REV3_PARTES", "E1,E3,X").split(",")
T_REV3 = {}


def guardar_rev3(tabla, nombre):
    tabla = pd.DataFrame(tabla)
    tabla.insert(0, "dataset", PUB_DATASET)
    tabla.to_csv(os.path.join(REV3_DIR, nombre), index=False)
    print(f"{nombre}: {len(tabla)} rows")
    return tabla


# ---------------------------------------------------------------- bootstrap (identical to revision 2)
_, INV3 = np.unique(GRUPO["test"], return_inverse=True)
G3 = INV3.max() + 1
W3 = np.random.default_rng(REV_SEMILLA_BOOT).multinomial(G3, np.full(G3, 1 / G3), size=REV3_B).astype(float)
NN3 = W3 @ np.bincount(INV3, minlength=G3).astype(float)


def remuestreo3(tarea, pred):
    e = errores(tarea, "test", pred)
    if tarea == "coordenadas":
        return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W3 @ np.bincount(INV3, e ** 2, minlength=G3)) / NN3)
    return float(np.mean(e)), (W3 @ np.bincount(INV3, e, minlength=G3)) / NN3


def p_boot3(d):
    return float(min(1.0, max(1.0 / REV3_B, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))))


def resumen_dif3(tarea, A, B_):
    esc = 1.0 if tarea == "coordenadas" else 100.0
    d = (A[1] - B_[1]) * esc
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"unidad": "m" if tarea == "coordenadas" else "puntos FDR", "estimacion": (A[0] - B_[0]) * esc,
            "ic_inf": lo, "ic_sup": hi, "excluye_cero": bool(lo > 0 or hi < 0), "p_bootstrap": p_boot3(d),
            "valor_a": A[0], "valor_b": B_[0]}


# ---------------------------------------------------------------- local baselines
def vacio3(tarea, s):
    return np.zeros((len(XS[s]), 2)) if tarea == "coordenadas" else np.zeros(len(XS[s]), dtype=int)


def local_dev3(modelo, tarea, p):
    loc = {c: crear_modelo(modelo, tarea, p).fit(XS["train"][CLIENTE_TRAIN == c], Y[tarea]["train"][CLIENTE_TRAIN == c]) for c in CLIENTES}
    out = {}
    for s in ("val", "test"):
        pr = vacio3(tarea, s)
        for c in CLIENTES:
            sel = DEV[s] == c
            if sel.any():
                pr[sel] = loc[c].predict(XS[s][sel])
        out[s] = pr
    del loc
    return out


def local_com3(modelo, tarea, p, k, pdev, router="central", modo="duro", tau=None, solape=0.0):
    """LOCAL-COM: one model per (community, device) with >= MIN_MUESTRAS_CLUSTER samples; the training community
    is the overlapped zone of mascaras_zona(k, solape) (solape = 0: base communities = variant b). LOCAL-DEV plays
    the global model (fallback below tau and for (community, device) pairs without a model).
    Also returns the share of queries answered by the fallback (hard/threshold: share of queries; soft: mean
    probability mass given to communities without a model for the query device; and the share by argmax)."""
    masks = mascaras_zona(k, solape)
    mods = {}
    for cc in range(k):
        for c in CLIENTES:
            sel = masks[cc] & (CLIENTE_TRAIN == c)
            if sel.sum() >= MIN_MUESTRAS_CLUSTER:
                mods[(cc, c)] = crear_modelo(modelo, tarea, p).fit(XS["train"][sel], Y[tarea]["train"][sel])
    R = router_proba(k, router)
    out = {}
    for s in ("val", "test"):
        Z = {}
        for cc in range(k):
            z = np.array(pdev[s], copy=True)
            for c in CLIENTES:
                if (cc, c) in mods:
                    sel = DEV[s] == c
                    if sel.any():
                        z[sel] = mods[(cc, c)].predict(XS[s][sel])
            Z[cc] = z
        out[s] = combinar({"global": pdev[s], "zonas": Z}, R[s], tarea, modo, tau)
        P = R[s]
        sin = np.array([[(cc, DEV[s][i]) not in mods for cc in range(k)] for i in range(len(P))])
        am = P.argmax(1)
        resp_am = sin[np.arange(len(P)), am]
        if modo == "umbral":
            resp_am = resp_am | (P.max(1) < tau)
        out[f"pct_respaldo_argmax_{s}"] = 100 * float(resp_am.mean())
        out[f"pct_respaldo_{s}"] = 100 * float((P * sin).sum(1).mean()) if modo == "suave" else out[f"pct_respaldo_argmax_{s}"]
    out["n_modelos"] = len(mods)
    out["n_train_por_modelo_media"] = float(np.mean([int((masks[cc] & (CLIENTE_TRAIN == c)).sum()) for cc, c in mods])) if mods else 0.0
    del mods
    return out


def params_mcw1_3(tarea):
    return dict(MEJORES[("xgboost", tarea)]["params"], min_child_weight=1)


def rejilla_c(modelo, tarea):
    base = dict(MEJORES[(modelo, tarea)]["params"])
    if modelo == "knn":
        return [{"k": a, "p": b, "weights": w} for a, b, w in itertools.product([1, 3, 5, 7, 11], [1, 2], ["uniform", "distance"])]
    if modelo == "xgboost":
        return [dict(base, max_depth=a, min_child_weight=b, n_estimators=c, learning_rate=d)
                for a, b, c, d in itertools.product([3, 6], [1, 5], [200, 500], [0.05, 0.1])]
    return [dict(base, hidden=h, lr=l) for h, l in itertools.product(["128-64", "256-128"], [1e-3, 3e-3])]


def candidato_fc(modelo, tarea, fam):
    """Local configuration that mirrors the extended FC: MLP = CG params with the hidden layers and lr of the
    federated model; KNN = k/p/weights of the federated KNN; XGBoost = CG with min_child_weight = 1."""
    pf = dict(MEJORES_FED[(modelo, tarea)]["params"])
    pf.update(fam.get("params", {}) if isinstance(fam, dict) else {})
    if modelo == "mlp":
        return dict(MEJORES[(modelo, tarea)]["params"], hidden=pf["hidden"], lr=float(pf["lr"]))
    if modelo == "knn":
        return {"k": int(pf["k"]), "p": int(pf["p"]), "weights": pf["weights"]}
    return params_mcw1_3(tarea)


def fam_de(b):
    return b["fam"] if isinstance(b["fam"], dict) else json.loads(b["fam"])


# ---------------------------------------------------------------- E1
if "E1" in REV3_PARTES:
    t0 = _t.perf_counter()
    REV_BASE3 = joblib.load(os.path.join(REV_DIR, "lineas_base_pred.joblib"))
    filas1, rej = [], []
    clave_v = lambda tarea, pr: metrica_err(tarea, errores(tarea, "val", pr))
    orden = sorted(itertools.product(MODELOS, TAREAS), key=lambda mt: (mt[0] != "mlp", mt[1] != "coordenadas"))
    for modelo, tarea in orden:
        bfc = candidatas(amp_rev, modelo, tarea, "FC").iloc[0]
        fam = fam_de(bfc)
        ent = str(bfc["entrenamiento"])
        delta = float(ent.replace("solape", "")) if ent.startswith("solape") else 0.0
        k_b, r_b, modo_b, tau_b = int(bfc["K"]), bfc["router"], str(bfc["inferencia"]).split("@")[0], _tau(bfc)
        info = {"K": k_b, "router": r_b, "inferencia": bfc["inferencia"], "tau": tau_b, "solape_FC_ampliada": delta,
                "entrenamiento_FC_ampliada": ent, "familia_FC_ampliada": bfc["familia"],
                "opcion_no_replicada": ent if ent in ("ajuste_fino", "hp_propio") else ""}
        A_fc = remuestreo3(tarea, PRED[(modelo, tarea, "FC", "ampliada")][1])
        p_b = params_mcw1_3(tarea) if modelo == "xgboost" else MEJORES[(modelo, tarea)]["params"]
        pdev_b = local_dev3(modelo, tarea, p_b) if modelo == "xgboost" else REV_BASE3[(modelo, tarea, "LOCAL-DEV")]
        res = {}
        for var, sol in (("b", 0.0), ("d", delta)):
            if var == "d" and delta == 0.0:
                res["d"] = res["b"]
                continue
            res[var] = local_com3(modelo, tarea, p_b, k_b, pdev_b, r_b, modo_b, tau_b, sol)
        grid = rejilla_c(modelo, tarea)
        cfc = candidato_fc(modelo, tarea, fam)
        if json.dumps(cfc, sort_keys=True) not in {json.dumps(g, sort_keys=True) for g in grid}:
            grid = grid + [cfc]
        mejor_e = None
        for p in grid:
            pdv = local_dev3(modelo, tarea, p)
            pcm = local_com3(modelo, tarea, p, k_b, pdv, r_b, modo_b, tau_b, delta)
            vc = clave_v(tarea, pcm["val"])
            rej.append({"tarea": tarea, "modelo": modelo, "params": json.dumps(p), "es_config_FC": p == cfc,
                        "solape": delta, "val_LOCAL-COM_e": vc, "test_LOCAL-COM_e": metrica_err(tarea, errores(tarea, "test", pcm["test"])),
                        "pct_respaldo_test": pcm["pct_respaldo_test"]})
            if mejor_e is None or mejor(tarea, vc, mejor_e[0]):
                mejor_e = (vc, p, pcm)
            gc.collect()
        res["e"] = mejor_e[2]
        for var in ("b", "d", "e"):
            r = res[var]
            filas1.append({"tarea": tarea, "modelo": modelo, "comparacion": "FC_ampliada-LOCAL-COM", "variante_local": var,
                           **resumen_dif3(tarea, A_fc, remuestreo3(tarea, r["test"])), "val_local": clave_v(tarea, r["val"]),
                           "val_FC_ampliada": float(bfc[f"val_{CLAVE_SELECCION[tarea][0]}"]),
                           "params_local": json.dumps(mejor_e[1]) if var == "e" else ("CG+mcw1" if modelo == "xgboost" else "CG"),
                           "solape_local": 0.0 if var == "b" else delta, "pct_respaldo_test": r["pct_respaldo_test"],
                           "pct_respaldo_argmax_test": r["pct_respaldo_argmax_test"], "pct_respaldo_val": r["pct_respaldo_val"],
                           "n_modelos_locales": r["n_modelos"], "n_train_por_modelo_media": r["n_train_por_modelo_media"],
                           "e_elige_config_FC": (mejor_e[1] == cfc) if var == "e" else None, **info})
        print(f"[E1] {modelo}/{tarea} done ({(_t.perf_counter() - t0) / 60:.1f} min)", flush=True)
    guardar_rev3(filas1, "bootstrap_locales_d_e.csv")
    guardar_rev3(rej, "rejilla_locales_e.csv")
    T_REV3["E1_s"] = _t.perf_counter() - t0

# ---------------------------------------------------------------- E3: LODO with refitted standardization and K-means
if "E3" in REV3_PARTES and PUB_DATASET in ("TUJI", "TUT"):
    t0 = _t.perf_counter()
    tarea = "coordenadas"
    X_raw3 = df[WAPS].to_numpy(dtype=np.float64)
    masc3 = np.isfinite(X_raw3) & (X_raw3 != RSSI_NO_DETECTADO)
    X_rssi3 = np.where(masc3, X_raw3, RSSI_IMPUTADO)
    del X_raw3
    POS_ALL = df[["Pos_x", "Pos_y"]].to_numpy()
    filas_e, filas_r = [], []
    for d in CLIENTES:
        mtr, mva, mte = CLIENTE_TRAIN != d, DEV["val"] != d, DEV["test"] == d
        gtr = idx["train"][mtr]
        sc = StandardScaler().fit(X_rssi3[gtr])
        Xn = np.hstack([sc.transform(X_rssi3), masc3.astype(np.float64)]).astype(np.float32)
        XSn = {s: Xn[idx[s]] for s in SPLITS}
        Xtr, ytr, cli_tr = XSn["train"][mtr], Y[tarea]["train"][mtr], CLIENTE_TRAIN[mtr]
        Xva, yva = XSn["val"][mva], Y[tarea]["val"][mva]
        Xte = XSn["test"][mte]
        otros = [c for c in CLIENTES if c != d]
        posu = df.iloc[gtr][["Pos_x", "Pos_y"]].drop_duplicates().reset_index(drop=True).to_numpy()
        CLN = {}

        def cl_n(k):
            if k not in CLN:
                CLN[k] = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=KMEANS_N_INIT).fit(posu).predict(POS_ALL).astype(int)
            return CLN[k]

        ks_r = sorted({k_ref(m, tarea, e) for m in MODELOS for e in ("CC", "FC")} |
                      ({2, 4, 7} if (PUB_DATASET == "TUJI" and str(d) == "5") else set()))
        for k in ks_r:
            lab_o = CL_TRUE[k][idx["train"]][mtr]
            ro = ExtraTreesClassifier(**ROUTER_PARAMS).fit(XS["train"][mtr], lab_o)
            acc_o = float(np.mean(ro.predict(XS["test"][mte]) == CL_TRUE[k][idx["test"]][mte]))
            lab_n = cl_n(k)[idx["train"]][mtr]
            rn = ExtraTreesClassifier(**ROUTER_PARAMS).fit(Xtr, lab_n)
            acc_n = float(np.mean(rn.predict(Xte) == cl_n(k)[idx["test"]][mte]))
            filas_r.append({"dispositivo_excluido": str(d), "K": k, "router_acc_test_lodo_original": acc_o,
                            "router_acc_test_lodo_reajustado": acc_n,
                            "ARI_comunidades_test_dispositivo": float(adjusted_rand_score(CL_TRUE[k][idx["test"]][mte], cl_n(k)[idx["test"]][mte])),
                            "n_test": int(mte.sum())})
            del ro, rn
        for modelo in MODELOS:
            p, pf = MEJORES[(modelo, tarea)]["params"], MEJORES_FED[(modelo, tarea)]["params"]
            cg = crear_modelo(modelo, tarea, p).fit(Xtr, ytr)
            fg = crear_modelo_fed(modelo, tarea, pf).fit([(Xtr[cli_tr == c], ytr[cli_tr == c]) for c in otros], Xva, yva)
            res = {"CG": (cg.predict(Xte),), "FG": (fg.predict(Xte),)}
            for estr in ("CC", "FC"):
                k = k_ref(modelo, tarea, estr)
                lab = cl_n(k)[idx["train"]][mtr]
                router = ExtraTreesClassifier(**ROUTER_PARAMS).fit(Xtr, lab)
                rv, rte = router.predict(Xva), router.predict(Xte)
                mods = {}
                for c in range(k):
                    sel = lab == c
                    if sel.sum() < MIN_MUESTRAS_CLUSTER:
                        continue
                    if estr == "CC":
                        mods[c] = crear_modelo(modelo, tarea, p).fit(Xtr[sel], ytr[sel])
                    else:
                        cz = [(Xtr[sel & (cli_tr == q)], ytr[sel & (cli_tr == q)]) for q in otros if (sel & (cli_tr == q)).any()]
                        mods[c] = crear_modelo_fed(modelo, tarea, pf).fit(cz, Xva[rv == c], yva[rv == c])
                g_resp = cg if estr == "CC" else fg
                pr, cub = predecir_por_comunidad(mods, tarea, Xte, rte, lambda g_resp=g_resp: g_resp)
                res[estr] = (pr, float(np.mean(rte == cl_n(k)[idx["test"]][mte])), float(cub.mean()))
                del router, mods
            for estr, v in res.items():
                filas_e.append({"dispositivo_excluido": str(d), "modelo": modelo, "tarea": tarea, "estrategia": estr,
                                "K": k_ref(modelo, tarea, estr), "n_test": int(mte.sum()),
                                "router_acc_test": v[1] if len(v) > 1 else None, "cobertura_test": v[2] if len(v) > 1 else None,
                                **metricas_rev(tarea, "test", v[0], mte)})
            del cg, fg
            gc.collect()
            print(f"[E3] {d} {modelo} done ({(_t.perf_counter() - t0) / 60:.1f} min)", flush=True)
    guardar_rev3(filas_e, "lodo_reajustado.csv")
    guardar_rev3(filas_r, "lodo_router_K.csv")
    T_REV3["E3_s"] = _t.perf_counter() - t0

# ---------------------------------------------------------------- X: seeds (ddof = 1) and chosen families for E4
if "X" in REV3_PARTES:
    amp_all = tabla_ampliaciones()
    filas_s, fams = [], {}
    for modelo in MODELOS:
        for tarea in TAREAS:
            clave, _ = CLAVE_SELECCION[tarea]
            for estr in ("FG", "CC", "FC"):
                cand = candidatas(amp_rev, modelo, tarea, estr)
                if cand.empty:
                    continue
                best = cand.iloc[0]
                fams[f"{modelo}|{tarea}|{estr}"] = {"fam": fam_de(best) if estr != "CC" else None, "entrenamiento": best["entrenamiento"],
                                                    "K": None if pd.isna(best.get("K")) else int(best["K"]), "router": best.get("router"),
                                                    "inferencia": best.get("inferencia"), "tau": _tau(best),
                                                    "familia": best["familia"], "val": float(best[f"val_{clave}"]), "test": float(best[f"test_{clave}"])}
                rv_ref = predicciones_referencia(modelo, tarea, estr)[0]
                eq, tipo_eq = fila_referencia_equivalente(cand, modelo, tarea, estr, metrica_err(tarea, errores(tarea, "val", rv_ref)))
                for origen, r in (("referencia_equivalente", eq), ("elegida", best)):
                    if r is None:
                        continue
                    m = ((amp_all["modelo"] == modelo) & (amp_all["tarea"] == tarea) & (amp_all["estrategia"] == estr) &
                         (amp_all["familia"] == r["familia"]) & (amp_all["entrenamiento"] == r["entrenamiento"]) &
                         (amp_all["K"].fillna(-1) == (r["K"] if pd.notna(r.get("K")) else -1)) &
                         (amp_all["router"].fillna("-") == (r["router"] if isinstance(r.get("router"), str) else "-")) &
                         (amp_all["inferencia"].fillna("-") == (r["inferencia"] if isinstance(r.get("inferencia"), str) else "-")))
                    t = amp_all[m].drop_duplicates("semilla")
                    v = t[f"test_{clave}"].to_numpy(dtype=float)
                    filas_s.append({"modelo": modelo, "tarea": tarea, "estrategia": estr, "origen": origen,
                                    "tipo_referencia": tipo_eq if origen != "elegida" else "", "config": f"{r['familia']} | {r['entrenamiento']}",
                                    "semillas": json.dumps(sorted(int(s) for s in t["semilla"])), "n_semillas": len(v),
                                    "test_media": float(v.mean()) if len(v) else np.nan,
                                    "sd_ddof0": float(v.std(ddof=0)) if len(v) else np.nan,
                                    "sd_ddof1": float(v.std(ddof=1)) if len(v) > 1 else np.nan, "metrica": clave})
    guardar_rev3(filas_s, "semillas_ddof1.csv")
    json.dump(fams, open(os.path.join(REV3_DIR, "familias_elegidas.json"), "w"), indent=1, default=str)

json.dump(T_REV3, open(os.path.join(REV3_DIR, "tiempos.json"), "w"), indent=2)
print("Revision 3 done:", REV3_PARTES, T_REV3)
