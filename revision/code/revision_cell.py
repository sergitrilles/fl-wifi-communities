# ============================
# 22. REVISION EXPERIMENTS
# ============================
# Runs after sections 1-21 with REUTILIZAR_RESULTADOS = True: reference models, predictions and
# section 20/21 results come from the cache of the final run. Selection uses validation only.
import math
from sklearn.ensemble import ExtraTreesRegressor

REV_PARTES = os.environ.get("REV_PARTES", "G,F,B,A,D1,C,E").split(",")
REV_DIR = os.path.join(directorio_resultados, "revision")
os.makedirs(REV_DIR, exist_ok=True)
REV_B = 2000
REV_SEMILLA_BOOT = 42
DEV = {s: df[COLUMNA_CLIENTE].astype(str).to_numpy()[idx[s]] for s in SPLITS}


def guardar_rev(tabla, nombre):
    tabla = pd.DataFrame(tabla)
    tabla.insert(0, "dataset", PUB_DATASET)
    tabla.to_csv(os.path.join(REV_DIR, nombre), index=False)
    print(f"{nombre}: {len(tabla)} rows")
    return tabla


def metricas_rev(tarea, s, pred, mask=None):
    yt = Y[tarea][s] if mask is None else Y[tarea][s][mask]
    if tarea == "coordenadas":
        e = np.linalg.norm(yt - pred, axis=1)
        return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "ME": float(e.mean()), "P90": float(np.percentile(e, 90)), "FDR": np.nan}
    return {"RMSE": np.nan, "ME": np.nan, "P90": np.nan, "FDR": float(np.mean(yt == np.asarray(pred).astype(int)))}


def k_ref(modelo, tarea, estr):
    return K_SEL.get((modelo, tarea, estr)) if estr in ("CC", "FC") else None


def run_ref(modelo, tarea, estr):
    return json.load(open(os.path.join(dir_runs, nombre_run(modelo, tarea, estr, k_ref(modelo, tarea, estr)) + ".json")))


amp_rev = tabla_ampliaciones()
amp_rev = amp_rev[amp_rev["semilla"] == RANDOM_SEED].reset_index(drop=True)
PRED = {}      # (modelo, tarea, estrategia, conjunto) -> (pred_val, pred_test)
for modelo in MODELOS:
    for tarea in TAREAS:
        for estr in ESTR_ORDEN:
            PRED[(modelo, tarea, estr, "referencia")] = predicciones_referencia(modelo, tarea, estr)
            if estr == "CG":
                PRED[(modelo, tarea, estr, "ampliada")] = PRED[(modelo, tarea, estr, "referencia")]
            else:
                PRED[(modelo, tarea, estr, "ampliada")] = predecir_fila(candidatas(amp_rev, modelo, tarea, estr).iloc[0])

# ---------------------------------------------------------------- G. checks
if "G" in REV_PARTES:
    pub_est_rev = pd.read_csv(os.path.join(dir_pub, "estadistica_por_combinacion.csv"))
    g = []
    for modelo in MODELOS:
        for tarea in TAREAS:
            for estr in ESTR_ORDEN:
                r = run_ref(modelo, tarea, estr)
                k = k_ref(modelo, tarea, estr)
                f = {"modelo": modelo, "tarea": tarea, "estrategia": estr, "K": k}
                for c in ("RMSE", "ME", "Mediana", "P90", "P95", "FDR"):
                    if c in r["test"]:
                        f[f"test_{c}"] = r["test"][c]
                for c in ("RMSE", "FDR"):
                    if c in r["val"]:
                        f[f"val_{c}"] = r["val"][c]
                fe = pub_est_rev[(pub_est_rev["modelo"] == modelo) & (pub_est_rev["tarea"] == tarea) & (pub_est_rev["estrategia"] == estr)]
                if len(fe):
                    f["tablaVI_test_ref"] = float(fe["test_ref"].iloc[0])
                    f["tablaVI_test_elegida"] = float(fe["test_elegida"].iloc[0])
                    f["tablaVI_mejora_rel_%"] = float(fe["mejora_rel_%"].iloc[0])
                if estr in ("CC", "FC"):
                    # share of queries answered by the global fallback, and clients per community
                    f["pct_test_respaldo_global"] = 100 * (1 - r["test"]["Cobertura"])
                    f["pct_val_respaldo_global"] = 100 * (1 - r["val"]["Cobertura"])
                    lab = CL_TRUE[k][idx["train"]]
                    con_modelo = [c for c in range(k) if (lab == c).sum() >= MIN_MUESTRAS_CLUSTER]
                    n_cli = [len(set(CLIENTE_TRAIN[lab == c])) for c in con_modelo]
                    f["comunidades_con_modelo"] = len(con_modelo)
                    f["comunidades_sin_modelo"] = int(k - len(con_modelo))
                    f["clientes_por_comunidad_media"] = float(np.mean(n_cli))
                    f["clientes_por_comunidad_min"] = int(np.min(n_cli))
                    f["n_clientes_total"] = len(CLIENTES)
                    f["mejor_ronda_media"] = r.get("mejor_ronda")
                elif estr == "FG":
                    f["mejor_ronda"] = r.get("mejor_ronda")
                g.append(f)
    guardar_rev(g, "comprobaciones_G.csv")

    # G3: FC with federated routers versus the central router (same candidate pool)
    pub_fc_rev = pd.read_csv(os.path.join(dir_pub, "fc_router_federado.csv"))
    g3 = []
    for (modelo, tarea), s3 in pub_fc_rev.groupby(["modelo", "tarea"]):
        clave, sentido = CLAVE_SELECCION[tarea]
        signo = 1 if sentido == "minimize" else -1
        c = s3[s3["variante"] == "central router only"].iloc[0]
        for _, r in s3.iterrows():
            g3.append({"modelo": modelo, "tarea": tarea, "variante": r["variante"], "config": r["config"], "router": r["router"],
                       "inferencia": r["inferencia"], "router_acc_test": r["router_acc_test"],
                       "val": r[f"val_{clave}"], "test": r[f"test_{clave}"],
                       "test_router_central": c[f"test_{clave}"], "config_router_central": c["config"],
                       "inferencia_router_central": c["inferencia"],
                       "cambio_vs_central": r[f"test_{clave}"] - c[f"test_{clave}"],
                       "cambio_rel_vs_central_%": 100 * (r[f"test_{clave}"] - c[f"test_{clave}"]) / c[f"test_{clave}"],
                       "peor_que_central": bool(signo * (r[f"test_{clave}"] - c[f"test_{clave}"]) > 0)})
    guardar_rev(g3, "routers_comparacion.csv")

    # G7: size of the XGBoost ensembles that are sent (full ensemble per visit) and visits, FG vs FC reference
    g7 = []
    for tarea in TAREAS:
        for estr in ("FG", "FC"):
            fila = amp_rev[(amp_rev["modelo"] == "xgboost") & (amp_rev["tarea"] == tarea) & (amp_rev["estrategia"] == estr) &
                           (amp_rev["familia"] == familia_referencia("xgboost", tarea)) &
                           (amp_rev["entrenamiento"].fillna("global").isin(["base", "global"]))]
            if estr == "FC":
                fila = fila[(fila["K"] == k_ref("xgboost", tarea, "FC")) & (fila["router"] == "central") & (fila["inferencia"] == "duro")]
            if len(fila):
                fila = fila.iloc[0]
                g7.append({"tarea": tarea, "estrategia": estr, "K": fila.get("K"), "comm_MB": fila.get("comm_MB"),
                           "mejor_ronda": fila.get("mejor_ronda"), "n_modelos": fila.get("n_modelos")})
    guardar_rev(g7, "comunicacion_xgb_G7.csv")

# ---------------------------------------------------------------- F. selected extended configurations
if "F" in REV_PARTES:
    filas_f = []
    for modelo in MODELOS:
        for tarea in TAREAS:
            clave, _ = CLAVE_SELECCION[tarea]
            for estr in ("FG", "CC", "FC"):
                cand = candidatas(amp_rev, modelo, tarea, estr)
                if cand.empty:
                    continue
                elegidas = [("elegida", cand.iloc[0])]
                if estr == "FC":
                    cc = cand[cand["router"] == "central"]
                    if len(cc):
                        elegidas.append(("elegida_solo_router_central", cc.iloc[0]))
                    fd = cand[cand["router"] != "central"]
                    if len(fd):
                        elegidas.append(("elegida_solo_router_federado", fd.iloc[0]))
                for origen, b in elegidas:
                    fam = b.get("fam") if isinstance(b.get("fam"), dict) else {}
                    ent = str(b.get("entrenamiento"))
                    filas_f.append({"modelo": modelo, "tarea": tarea, "estrategia": estr, "origen": origen,
                                    "familia": b["familia"], "grupo": b.get("grupo"), "fam_json": json.dumps(fam, default=str),
                                    "entrenamiento": ent, "solape": float(ent.replace("solape", "")) if ent.startswith("solape") else 0.0,
                                    "ajuste_fino": ent == "ajuste_fino", "hp_propio": ent == "hp_propio",
                                    "router": b.get("router"), "inferencia": b.get("inferencia"), "tau": b.get("tau"),
                                    "K": b.get("K"), "metrica": clave, "val": b[f"val_{clave}"], "test": b[f"test_{clave}"],
                                    "router_acc_test": b.get("router_acc_test"), "comm_MB": b.get("comm_MB"),
                                    "n_configuraciones": len(cand)})
    guardar_rev(filas_f, "ampliada_seleccion.csv")

# ---------------------------------------------------------------- B. baselines
REV_BASE = {}
if "B" in REV_PARTES:
    filas_b = []
    for tarea in TAREAS:
        # B4: global Extra Trees with the router settings
        kw = {c: v for c, v in ROUTER_PARAMS.items() if c != "class_weight"}
        m = (ExtraTreesRegressor(**kw) if tarea == "coordenadas" else ExtraTreesClassifier(**ROUTER_PARAMS)).fit(XS["train"], Y[tarea]["train"])
        for s in ("val", "test"):
            filas_b.append({"linea_base": "B4_ExtraTrees_global", "modelo": "extratrees", "tarea": tarea, "K": None, "split": s,
                            **metricas_rev(tarea, s, m.predict(XS[s]))})
        del m
        # B3: centroid (or majority floor) of the community chosen by the router
        for k in K_LISTA:
            rt = obtener_router(k)
            lab = CL_TRUE[k][idx["train"]]
            if tarea == "coordenadas":
                tabla_c = np.array([Y_COORD[idx["train"]][lab == c].mean(axis=0) for c in range(k)])
            else:
                tabla_c = np.array([pd.Series(Y_FLOOR[idx["train"]][lab == c]).mode().iloc[0] for c in range(k)])
            for s in ("val", "test"):
                filas_b.append({"linea_base": "B3_centroide_comunidad", "modelo": "router", "tarea": tarea, "K": k, "split": s,
                                "K_seleccion_val": False, **metricas_rev(tarea, s, tabla_c[rt[s]])})
        for modelo in MODELOS:
            p = MEJORES[(modelo, tarea)]["params"]
            # B1: LOCAL-DEV, one model per device with the CG hyperparameters
            loc = {c: crear_modelo(modelo, tarea, p).fit(XS["train"][CLIENTE_TRAIN == c], Y[tarea]["train"][CLIENTE_TRAIN == c]) for c in CLIENTES}
            pred_dev = {}
            for s in ("val", "test"):
                pr = np.zeros((len(XS[s]), 2)) if tarea == "coordenadas" else np.zeros(len(XS[s]), dtype=int)
                sin_modelo = ~np.isin(DEV[s], CLIENTES)
                for c in CLIENTES:
                    sel = DEV[s] == c
                    if sel.any():
                        pr[sel] = loc[c].predict(XS[s][sel])
                pred_dev[s] = pr
                filas_b.append({"linea_base": "B1_LOCAL_DEV", "modelo": modelo, "tarea": tarea, "K": None, "split": s,
                                "consultas_sin_modelo_dispositivo": int(sin_modelo.sum()), **metricas_rev(tarea, s, pr)})
            REV_BASE[(modelo, tarea, "LOCAL-DEV")] = pred_dev
            del loc
            # B2: LOCAL-COM, same router and K as FC; one model per (community, device); LOCAL-DEV when < 10 fingerprints
            k = k_ref(modelo, tarea, "FC")
            rt = obtener_router(k)
            lab = CL_TRUE[k][idx["train"]]
            modelos_cd = {}
            for cc in range(k):
                for c in CLIENTES:
                    sel = (lab == cc) & (CLIENTE_TRAIN == c)
                    if sel.sum() >= MIN_MUESTRAS_CLUSTER:
                        modelos_cd[(cc, c)] = crear_modelo(modelo, tarea, p).fit(XS["train"][sel], Y[tarea]["train"][sel])
            pred_com = {}
            for s in ("val", "test"):
                pr = np.array(pred_dev[s], copy=True)
                usa = np.zeros(len(pr), dtype=bool)
                for (cc, c), mm in modelos_cd.items():
                    sel = (rt[s] == cc) & (DEV[s] == c)
                    if sel.any():
                        pr[sel] = mm.predict(XS[s][sel])
                        usa[sel] = True
                pred_com[s] = pr
                filas_b.append({"linea_base": "B2_LOCAL_COM", "modelo": modelo, "tarea": tarea, "K": k, "split": s,
                                "pct_consultas_modelo_comunidad_dispositivo": 100 * usa.mean(),
                                "n_modelos_comunidad_dispositivo": len(modelos_cd), **metricas_rev(tarea, s, pr)})
            REV_BASE[(modelo, tarea, "LOCAL-COM")] = pred_com
            del modelos_cd
            gc.collect()
            print(f"[B] {modelo}/{tarea} done")
    guardar_rev(filas_b, "lineas_base.csv")
    joblib.dump(REV_BASE, os.path.join(REV_DIR, "lineas_base_pred.joblib"), compress=3)

# ---------------------------------------------------------------- A. paired bootstrap between strategies
if "A" in REV_PARTES:
    if not REV_BASE and os.path.exists(os.path.join(REV_DIR, "lineas_base_pred.joblib")):
        REV_BASE = joblib.load(os.path.join(REV_DIR, "lineas_base_pred.joblib"))
    _, inv = np.unique(GRUPO["test"], return_inverse=True)
    G_n = inv.max() + 1
    n_g = np.bincount(inv, minlength=G_n).astype(float)
    W = np.random.default_rng(REV_SEMILLA_BOOT).multinomial(G_n, np.full(G_n, 1 / G_n), size=REV_B).astype(float)
    nn_w = W @ n_g

    def remuestreo(tarea, pred):
        """Point metric on test and its value in each bootstrap resample (resampling reference positions)."""
        e = errores(tarea, "test", pred)
        if tarea == "coordenadas":
            return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W @ np.bincount(inv, e ** 2, minlength=G_n)) / nn_w)
        return float(np.mean(e)), (W @ np.bincount(inv, e, minlength=G_n)) / nn_w

    filas_a = []
    for modelo in MODELOS:
        for tarea in TAREAS:
            escala = 1.0 if tarea == "coordenadas" else 100.0          # floor: percentage points of FDR
            for conjunto in ("referencia", "ampliada"):
                M = {e: remuestreo(tarea, PRED[(modelo, tarea, e, conjunto)][1]) for e in ESTR_ORDEN}
                comps = [("CC-CG", "CC", "CG"), ("FC-FG", "FC", "FG"), ("FC-CC", "FC", "CC"), ("FG-CG", "FG", "CG")]
                if conjunto == "referencia":
                    for b in ("LOCAL-COM", "LOCAL-DEV"):
                        if (modelo, tarea, b) in REV_BASE:
                            M[b] = remuestreo(tarea, REV_BASE[(modelo, tarea, b)]["test"])
                    comps += [("FC-LOCAL-COM", "FC", "LOCAL-COM"), ("FG-LOCAL-DEV", "FG", "LOCAL-DEV")]
                for nombre, a, b in comps:
                    if a not in M or b not in M:
                        continue
                    d = (M[a][1] - M[b][1]) * escala
                    rel = 100 * (M[a][1] - M[b][1]) / M[b][1]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    rlo, rhi = np.percentile(rel, [2.5, 97.5])
                    filas_a.append({"tarea": tarea, "modelo": modelo, "comparacion": nombre, "conjunto": conjunto,
                                    "unidad": "m" if tarea == "coordenadas" else "puntos FDR",
                                    "estimacion": (M[a][0] - M[b][0]) * escala, "ic_inf": lo, "ic_sup": hi,
                                    "excluye_cero": bool(lo > 0 or hi < 0),
                                    "estimacion_rel_%": 100 * (M[a][0] - M[b][0]) / M[b][0], "ic_rel_inf_%": rlo, "ic_rel_sup_%": rhi,
                                    "valor_a": M[a][0], "valor_b": M[b][0]})
                I = ((M["FC"][1] - M["FG"][1]) - (M["CC"][1] - M["CG"][1])) * escala
                lo, hi = np.percentile(I, [2.5, 97.5])
                filas_a.append({"tarea": tarea, "modelo": modelo, "comparacion": "I=(FC-FG)-(CC-CG)", "conjunto": conjunto,
                                "unidad": "m" if tarea == "coordenadas" else "puntos FDR",
                                "estimacion": ((M["FC"][0] - M["FG"][0]) - (M["CC"][0] - M["CG"][0])) * escala,
                                "ic_inf": lo, "ic_sup": hi, "excluye_cero": bool(lo > 0 or hi < 0)})
    guardar_rev(filas_a, "bootstrap_estrategias.csv")

# ---------------------------------------------------------------- D1. CG with extra model seeds
if "D1" in REV_PARTES:
    filas_d1 = []
    for modelo in MODELOS:
        for tarea in TAREAS:
            for s_ in [RANDOM_SEED] + list(AMP_SEMILLAS_EXTRA):
                if modelo == "knn" and s_ != RANDOM_SEED:
                    continue                                          # KNN is deterministic
                with semilla_modelo(s_):
                    m = crear_modelo(modelo, tarea, MEJORES[(modelo, tarea)]["params"]).fit(XS["train"], Y[tarea]["train"])
                    for s in ("val", "test"):
                        filas_d1.append({"modelo": modelo, "tarea": tarea, "estrategia": "CG", "semilla": s_, "split": s,
                                         **metricas_rev(tarea, s, m.predict(XS[s]))})
                del m
    guardar_rev(filas_d1, "cg_semillas.csv")

# ---------------------------------------------------------------- C. FG with matched capacity
if "C" in REV_PARTES:
    filas_c, curvas = [], []
    n_cli = len(CLIENTES)
    _ciclos_ref, _rondas_ref = FED_XGB_CICLOS, FED_MLP_RONDAS
    for tarea in TAREAS:
        clave, _ = CLAVE_SELECCION[tarea]
        # XGBoost: cycles so that the trees per output reach the CG count (best cycle still chosen on validation)
        pf = dict(MEJORES_FED[("xgboost", tarea)]["params"])
        lr = int(pf.get("local_rounds", 1))
        n_cg = int(MEJORES[("xgboost", tarea)]["params"]["n_estimators"])
        ciclos = int(math.ceil(n_cg / (n_cli * lr)))
        FED_XGB_CICLOS = ciclos
        t0 = time.perf_counter()
        m = crear_modelo_fed("xgboost", tarea, pf).fit(datos_clientes(tarea), XS["val"], Y[tarea]["val"])
        FED_XGB_CICLOS = _ciclos_ref
        ref = run_ref("xgboost", tarea, "FG")
        filas_c.append({"modelo": "xgboost", "tarea": tarea, "config": f"ciclico ciclos={ciclos} local_rounds={lr}",
                        "rondas_o_ciclos": ciclos, "arboles_por_salida_max": ciclos * n_cli * lr, "arboles_CG": n_cg,
                        "mejor_ciclo": m.mejor_ronda_, "t_fit_s": time.perf_counter() - t0,
                        **{f"val_{c}": v for c, v in metricas_rev(tarea, "val", m.predict(XS["val"])).items()},
                        **{f"test_{c}": v for c, v in metricas_rev(tarea, "test", m.predict(XS["test"])).items()},
                        "val_FG_ref": ref["val"][clave], "test_FG_ref": ref["test"][clave],
                        "ciclos_ref": _ciclos_ref, "arboles_por_salida_ref": _ciclos_ref * n_cli * lr, "mejor_ciclo_ref": ref.get("mejor_ronda")})
        del m
        # validation curves per cycle and per client visit (SOD and UJI)
        if PUB_DATASET in ("SODIndoorLoc", "UJIIndoorLoc"):
            aux = XGBCiclico(tarea, pf)
            cl = datos_clientes(tarea)
            le = LabelEncoder().fit(np.concatenate([y for _, y in cl])) if tarea == "planta" else None
            cod = (lambda y: y) if tarea == "coordenadas" else (lambda y: le.transform(y))
            salidas = [("reg:squarederror", None)] * 2 if tarea == "coordenadas" else [("multi:softprob", len(le.classes_))]
            dv, dt = xgb.DMatrix(XS["val"]), xgb.DMatrix(XS["test"])
            yv, yt = cod(Y[tarea]["val"]), cod(Y[tarea]["test"])
            for etiqueta, nc in (("referencia", _ciclos_ref), ("capacidad_igualada", ciclos)):
                rng = np.random.default_rng(RANDOM_SEED)                  # same order as XGBCiclico
                bst = [None] * len(salidas)
                visita = 0
                for ciclo in range(nc):
                    for c in rng.permutation(len(cl)):
                        Xc, yc = cl[c][0], cod(cl[c][1])
                        for j, (obj, ncl) in enumerate(salidas):
                            et = yc[:, j] if tarea == "coordenadas" else yc
                            bst[j] = xgb.train(aux._params(obj, ncl), xgb.DMatrix(Xc, label=et), num_boost_round=lr, xgb_model=bst[j])
                        visita += 1
                        pred = lambda dm: np.column_stack([b.predict(dm) for b in bst]) if tarea == "coordenadas" else bst[0].predict(dm).argmax(1)
                        cfg = json.loads(bst[0].save_config())["learner"]["learner_model_param"]
                        curvas.append({"tarea": tarea, "curva": etiqueta, "ciclo": ciclo + 1, "visita": visita,
                                       "cliente": CLIENTES[c] if len(cl) == n_cli else int(c),
                                       "val_perdida": perdida_val(tarea, yv, pred(dv)), "test_perdida": perdida_val(tarea, yt, pred(dt)),
                                       "perdida_cliente_visitado": perdida_val(tarea, yc, pred(xgb.DMatrix(Xc))),
                                       "arboles_por_salida": bst[0].num_boosted_rounds(), "base_score_salida0": cfg.get("base_score"),
                                       "base_score_salida1": json.loads(bst[1].save_config())["learner"]["learner_model_param"].get("base_score") if len(bst) > 1 else None})
            del aux
        # MLP: 120 FedAvg rounds instead of 40
        FED_MLP_RONDAS = 120
        t0 = time.perf_counter()
        m = crear_modelo_fed("mlp", tarea, MEJORES_FED[("mlp", tarea)]["params"]).fit(datos_clientes(tarea), XS["val"], Y[tarea]["val"])
        FED_MLP_RONDAS = _rondas_ref
        ref = run_ref("mlp", tarea, "FG")
        filas_c.append({"modelo": "mlp", "tarea": tarea, "config": "FedAvg rondas=120", "rondas_o_ciclos": 120,
                        "mejor_ciclo": m.mejor_ronda_, "t_fit_s": time.perf_counter() - t0,
                        **{f"val_{c}": v for c, v in metricas_rev(tarea, "val", m.predict(XS["val"])).items()},
                        **{f"test_{c}": v for c, v in metricas_rev(tarea, "test", m.predict(XS["test"])).items()},
                        "val_FG_ref": ref["val"][clave], "test_FG_ref": ref["test"][clave],
                        "ciclos_ref": _rondas_ref, "mejor_ciclo_ref": ref.get("mejor_ronda")})
        del m
        gc.collect()
        print(f"[C] {tarea} done")
    guardar_rev(filas_c, "fg_capacidad.csv")
    if curvas:
        guardar_rev(curvas, "curvas_fg_xgb.csv")

# ---------------------------------------------------------------- E. leave one device out
if "E" in REV_PARTES and PUB_DATASET in ("TUJI", "TUT"):
    filas_e = []
    tarea = "coordenadas"
    for d in CLIENTES:
        mtr, mva, mte = CLIENTE_TRAIN != d, DEV["val"] != d, DEV["test"] == d
        Xtr, ytr, cli_tr = XS["train"][mtr], Y[tarea]["train"][mtr], CLIENTE_TRAIN[mtr]
        Xva, yva = XS["val"][mva], Y[tarea]["val"][mva]
        Xte = XS["test"][mte]
        otros = [c for c in CLIENTES if c != d]
        for modelo in MODELOS:
            p, pf = MEJORES[(modelo, tarea)]["params"], MEJORES_FED[(modelo, tarea)]["params"]
            cg = crear_modelo(modelo, tarea, p).fit(Xtr, ytr)
            fg = crear_modelo_fed(modelo, tarea, pf).fit([(Xtr[cli_tr == c], ytr[cli_tr == c]) for c in otros], Xva, yva)
            res = {"CG": (cg.predict(Xte), None), "FG": (fg.predict(Xte), None)}
            for estr in ("CC", "FC"):
                k = k_ref(modelo, tarea, estr)
                lab = CL_TRUE[k][idx["train"]][mtr]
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
                res[estr] = (pr, float(np.mean(rte == CL_TRUE[k][idx["test"]][mte])), float(cub.mean()))
                del router, mods
            for estr, v in res.items():
                filas_e.append({"dispositivo_excluido": d, "modelo": modelo, "tarea": tarea, "estrategia": estr,
                                "K": k_ref(modelo, tarea, estr), "n_test": int(mte.sum()),
                                "router_acc_test": v[1] if len(v) > 2 else None, "cobertura_test": v[2] if len(v) > 2 else None,
                                **metricas_rev(tarea, "test", v[0], mte)})
            del cg, fg
            gc.collect()
            print(f"[E] {d} {modelo} done")
    guardar_rev(filas_e, "lodo.csv")

print("Revision done:", REV_PARTES, "->", REV_DIR)
