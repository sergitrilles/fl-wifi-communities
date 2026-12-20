# ============================
# 23. REVISION 2 (runs after the setup cell of section 22: PRED, amp_rev, DEV, helpers)
# ============================
# 1) bootstrap of the extended FG/FC versus the local baselines (a: existing, b: same K/router/inference as the
#    extended FC, c: own small hyperparameter search chosen on validation)
# 2) the section 22 bootstrap with 10000 resamples and p-values (Holm is applied afterwards over the 5 datasets)
# 3) real communication: federated KNN per query (participating clients only) and cyclic XGBoost (bytes of the
#    serialized booster per visit)
# 4) extras: TUJI leave-one-device-out per device, UJI FC-MLP floor K=3/K=4
import time as _t
REV2_DIR = os.path.join(directorio_resultados, "revision2")
os.makedirs(REV2_DIR, exist_ok=True)
REV2_B = 10000
REV2_PARTES = os.environ.get("REV2_PARTES", "1,2,3,X").split(",")
T_REV2 = {}


def guardar_rev2(tabla, nombre):
    tabla = pd.DataFrame(tabla)
    tabla.insert(0, "dataset", PUB_DATASET)
    tabla.to_csv(os.path.join(REV2_DIR, nombre), index=False)
    print(f"{nombre}: {len(tabla)} rows")
    return tabla


# ---------------------------------------------------------------- bootstrap with 10000 resamples by reference position
_, INV2 = np.unique(GRUPO["test"], return_inverse=True)
G2 = INV2.max() + 1
W2 = np.random.default_rng(REV_SEMILLA_BOOT).multinomial(G2, np.full(G2, 1 / G2), size=REV2_B).astype(float)
NN2 = W2 @ np.bincount(INV2, minlength=G2).astype(float)


def remuestreo2(tarea, pred):
    e = errores(tarea, "test", pred)
    if tarea == "coordenadas":
        return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W2 @ np.bincount(INV2, e ** 2, minlength=G2)) / NN2)
    return float(np.mean(e)), (W2 @ np.bincount(INV2, e, minlength=G2)) / NN2


def p_boot(d):
    return float(min(1.0, max(1.0 / REV2_B, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))))


def resumen_dif(tarea, A, B_):
    esc = 1.0 if tarea == "coordenadas" else 100.0
    d = (A[1] - B_[1]) * esc
    lo, hi = np.percentile(d, [2.5, 97.5])
    rel = 100 * (A[1] - B_[1]) / B_[1]
    rlo, rhi = np.percentile(rel, [2.5, 97.5])
    return {"unidad": "m" if tarea == "coordenadas" else "puntos FDR", "estimacion": (A[0] - B_[0]) * esc,
            "ic_inf": lo, "ic_sup": hi, "excluye_cero": bool(lo > 0 or hi < 0), "p_bootstrap": p_boot(d),
            "estimacion_rel_%": 100 * (A[0] - B_[0]) / B_[0], "ic_rel_inf_%": rlo, "ic_rel_sup_%": rhi,
            "valor_a": A[0], "valor_b": B_[0]}


# ---------------------------------------------------------------- local baselines
REV_BASE = joblib.load(os.path.join(REV_DIR, "lineas_base_pred.joblib"))      # LOCAL-DEV / LOCAL-COM of section 22 (B)


def vacio(tarea, s):
    return np.zeros((len(XS[s]), 2)) if tarea == "coordenadas" else np.zeros(len(XS[s]), dtype=int)


def local_dev(modelo, tarea, p):
    """LOCAL-DEV: one model per device; each query is answered by the model of its own device."""
    loc = {c: crear_modelo(modelo, tarea, p).fit(XS["train"][CLIENTE_TRAIN == c], Y[tarea]["train"][CLIENTE_TRAIN == c]) for c in CLIENTES}
    out = {}
    for s in ("val", "test"):
        pr = vacio(tarea, s)
        for c in CLIENTES:
            sel = DEV[s] == c
            if sel.any():
                pr[sel] = loc[c].predict(XS[s][sel])
        out[s] = pr
    out["sin_modelo"] = int((~np.isin(DEV["test"], CLIENTES)).sum())
    del loc
    return out


def local_com(modelo, tarea, p, k, pdev, router="central", modo="duro", tau=None):
    """LOCAL-COM: one model per (community, device) with >= MIN_MUESTRAS_CLUSTER samples, LOCAL-DEV otherwise.
    The community comes from the given router and inference rule (combinar: duro / umbral / suave), with LOCAL-DEV
    in the role of the global model (fallback below the threshold and for communities without a model)."""
    lab = CL_TRUE[k][idx["train"]]
    mods = {}
    for cc in range(k):
        for c in CLIENTES:
            sel = (lab == cc) & (CLIENTE_TRAIN == c)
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
    out["n_modelos"] = len(mods)
    del mods
    return out


def params_mcw1(tarea):
    return dict(MEJORES[("xgboost", tarea)]["params"], min_child_weight=1)


def rejilla_local(modelo, tarea):
    base = dict(MEJORES[(modelo, tarea)]["params"])
    if modelo == "knn":
        return [{"k": a, "p": b, "weights": w} for a, b, w in itertools.product([1, 3, 5, 7, 11], [1, 2], ["uniform", "distance"])]
    if modelo == "xgboost":
        return [dict(base, max_depth=a, min_child_weight=b, n_estimators=c, learning_rate=d)
                for a, b, c, d in itertools.product([3, 6], [1, 5], [200, 500], [0.05, 0.1])]
    return [dict(base, hidden=h, lr=l) for h, l in itertools.product(["128-64", "256-128"], [1e-3, 3e-3])]


XGB_MCW1 = {}
if "1" in REV2_PARTES or "2" in REV2_PARTES:
    t0 = _t.perf_counter()
    for tarea in TAREAS:
        pd_ = local_dev("xgboost", tarea, params_mcw1(tarea))
        k = k_ref("xgboost", tarea, "FC")
        pc_ = local_com("xgboost", tarea, params_mcw1(tarea), k, pd_)
        XGB_MCW1[(tarea, "LOCAL-DEV")], XGB_MCW1[(tarea, "LOCAL-COM")] = pd_, pc_
        print(f"[mcw1] {tarea}: test LOCAL-DEV {metrica_err(tarea, errores(tarea, 'test', pd_['test'])):.4f}  "
              f"LOCAL-COM {metrica_err(tarea, errores(tarea, 'test', pc_['test'])):.4f}")
    T_REV2["xgb_mcw1_s"] = _t.perf_counter() - t0


def base_local(modelo, tarea, nombre):
    """Variant (a): existing baseline (XGBoost: min_child_weight = 1)."""
    if modelo == "xgboost":
        return XGB_MCW1[(tarea, nombre)]
    return REV_BASE[(modelo, tarea, nombre)]


# ---------------------------------------------------------------- 1. extended FG/FC versus local baselines
if "1" in REV2_PARTES:
    t0 = _t.perf_counter()
    filas1, sel_c = [], []
    clave_v = lambda tarea, pr: metrica_err(tarea, errores(tarea, "val", pr))
    for modelo in MODELOS:
        for tarea in TAREAS:
            clave, sentido = CLAVE_SELECCION[tarea]
            fg = PRED[(modelo, tarea, "FG", "ampliada")]
            fc = PRED[(modelo, tarea, "FC", "ampliada")]
            bfc = candidatas(amp_rev, modelo, tarea, "FC").iloc[0]
            k_b, r_b, modo_b, tau_b = int(bfc["K"]), bfc["router"], str(bfc["inferencia"]).split("@")[0], _tau(bfc)
            info_b = {"K_b": k_b, "router_b": r_b, "inferencia_b": bfc["inferencia"], "entrenamiento_FC_ampliada": bfc["entrenamiento"],
                      "familia_FC_ampliada": bfc["familia"], "K_a": k_ref(modelo, tarea, "FC")}
            A_fg, A_fc = remuestreo2(tarea, fg[1]), remuestreo2(tarea, fc[1])
            # (a)
            la_dev, la_com = base_local(modelo, tarea, "LOCAL-DEV"), base_local(modelo, tarea, "LOCAL-COM")
            filas1.append({"tarea": tarea, "modelo": modelo, "comparacion": "FG_ampliada-LOCAL-DEV", "variante_local": "a",
                           **resumen_dif(tarea, A_fg, remuestreo2(tarea, la_dev["test"])), "val_local": clave_v(tarea, la_dev["val"]),
                           "params_local": "CG" + ("+mcw1" if modelo == "xgboost" else "")})
            filas1.append({"tarea": tarea, "modelo": modelo, "comparacion": "FC_ampliada-LOCAL-COM", "variante_local": "a",
                           **resumen_dif(tarea, A_fc, remuestreo2(tarea, la_com["test"])), "val_local": clave_v(tarea, la_com["val"]),
                           "params_local": "CG" + ("+mcw1" if modelo == "xgboost" else ""), **info_b,
                           "nota": "K and central hard router of the reference FC"})
            # (b) same K, router and inference rule as the extended FC
            p_b = params_mcw1(tarea) if modelo == "xgboost" else MEJORES[(modelo, tarea)]["params"]
            pdev_b = XGB_MCW1[(tarea, "LOCAL-DEV")] if modelo == "xgboost" else REV_BASE[(modelo, tarea, "LOCAL-DEV")]
            lb = local_com(modelo, tarea, p_b, k_b, pdev_b, r_b, modo_b, tau_b)
            filas1.append({"tarea": tarea, "modelo": modelo, "comparacion": "FC_ampliada-LOCAL-COM", "variante_local": "b",
                           **resumen_dif(tarea, A_fc, remuestreo2(tarea, lb["test"])), "val_local": clave_v(tarea, lb["val"]),
                           "params_local": "CG" + ("+mcw1" if modelo == "xgboost" else ""), **info_b,
                           "nota": "same K/router/inference (and tau) as the extended FC; LOCAL-DEV plays the global model; base zones (no overlap)"})
            # (c) own hyperparameter search (one configuration for all local models, chosen on validation)
            mejor_dev, mejor_com = None, None
            for p in rejilla_local(modelo, tarea):
                pdv = local_dev(modelo, tarea, p)
                pcm = local_com(modelo, tarea, p, k_b, pdv, r_b, modo_b, tau_b)
                vd, vc = clave_v(tarea, pdv["val"]), clave_v(tarea, pcm["val"])
                sel_c.append({"tarea": tarea, "modelo": modelo, "params": json.dumps(p), "val_LOCAL-DEV": vd, "val_LOCAL-COM": vc,
                              "test_LOCAL-DEV": metrica_err(tarea, errores(tarea, "test", pdv["test"])),
                              "test_LOCAL-COM": metrica_err(tarea, errores(tarea, "test", pcm["test"]))})
                if mejor_dev is None or mejor(tarea, vd, mejor_dev[0]):
                    mejor_dev = (vd, p, pdv)
                if mejor_com is None or mejor(tarea, vc, mejor_com[0]):
                    mejor_com = (vc, p, pcm)
                gc.collect()
            filas1.append({"tarea": tarea, "modelo": modelo, "comparacion": "FG_ampliada-LOCAL-DEV", "variante_local": "c",
                           **resumen_dif(tarea, A_fg, remuestreo2(tarea, mejor_dev[2]["test"])), "val_local": mejor_dev[0],
                           "params_local": json.dumps(mejor_dev[1])})
            filas1.append({"tarea": tarea, "modelo": modelo, "comparacion": "FC_ampliada-LOCAL-COM", "variante_local": "c",
                           **resumen_dif(tarea, A_fc, remuestreo2(tarea, mejor_com[2]["test"])), "val_local": mejor_com[0],
                           "params_local": json.dumps(mejor_com[1]), **info_b,
                           "nota": "own grid chosen on validation; same K/router/inference as the extended FC"})
            print(f"[1] {modelo}/{tarea} done ({(_t.perf_counter() - t0) / 60:.1f} min)")
    guardar_rev2(filas1, "bootstrap_ampliada_locales.csv")
    guardar_rev2(sel_c, "rejilla_locales_validacion.csv")
    T_REV2["analisis1_s"] = _t.perf_counter() - t0

# ---------------------------------------------------------------- 2. section 22 bootstrap with 10000 resamples
if "2" in REV2_PARTES:
    t0 = _t.perf_counter()
    filas2 = []
    for modelo in MODELOS:
        for tarea in TAREAS:
            for conjunto in ("referencia", "ampliada"):
                M = {e: remuestreo2(tarea, PRED[(modelo, tarea, e, conjunto)][1]) for e in ESTR_ORDEN}
                comps = [("CC-CG", "CC", "CG"), ("FC-FG", "FC", "FG"), ("FC-CC", "FC", "CC"), ("FG-CG", "FG", "CG")]
                if conjunto == "referencia":
                    for b in ("LOCAL-COM", "LOCAL-DEV"):
                        M[b] = remuestreo2(tarea, REV_BASE[(modelo, tarea, b)]["test"])
                    comps += [("FC-LOCAL-COM", "FC", "LOCAL-COM"), ("FG-LOCAL-DEV", "FG", "LOCAL-DEV")]
                    if modelo == "xgboost":
                        for b in ("LOCAL-COM", "LOCAL-DEV"):
                            M[b + "_mcw1"] = remuestreo2(tarea, XGB_MCW1[(tarea, b)]["test"])
                        comps += [("FC-LOCAL-COM_mcw1", "FC", "LOCAL-COM_mcw1"), ("FG-LOCAL-DEV_mcw1", "FG", "LOCAL-DEV_mcw1")]
                for nombre, a, b in comps:
                    filas2.append({"tarea": tarea, "modelo": modelo, "comparacion": nombre, "conjunto": conjunto, **resumen_dif(tarea, M[a], M[b])})
                esc = 1.0 if tarea == "coordenadas" else 100.0
                I = ((M["FC"][1] - M["FG"][1]) - (M["CC"][1] - M["CG"][1])) * esc
                lo, hi = np.percentile(I, [2.5, 97.5])
                filas2.append({"tarea": tarea, "modelo": modelo, "comparacion": "I=(FC-FG)-(CC-CG)", "conjunto": conjunto,
                               "unidad": "m" if tarea == "coordenadas" else "puntos FDR",
                               "estimacion": ((M["FC"][0] - M["FG"][0]) - (M["CC"][0] - M["CG"][0])) * esc,
                               "ic_inf": lo, "ic_sup": hi, "excluye_cero": bool(lo > 0 or hi < 0), "p_bootstrap": p_boot(I)})
    guardar_rev2(filas2, "bootstrap_10000.csv")
    T_REV2["analisis2_s"] = _t.perf_counter() - t0

# ---------------------------------------------------------------- 3a. federated KNN: real bytes per query
if "3" in REV2_PARTES:
    t0 = _t.perf_counter()
    filas3a = []
    N_CLI_TRAIN = {c: int((CLIENTE_TRAIN == c).sum()) for c in CLIENTES}
    for tarea in TAREAS:
        dim = 2 if tarea == "coordenadas" else 1
        r_cand = 8 + 8 * dim                                      # distance + target per candidate (as kb_consulta)
        for conjunto in ("referencia", "ampliada"):
            for estr in ("FG", "FC"):
                if conjunto == "referencia":
                    fam, entren = {"tipo": "fusion"}, "base"
                    if estr == "FC":
                        k_z, router, modo, tau, solape = k_ref("knn", tarea, "FC"), "central", "duro", None, 0.0
                    else:
                        k_z, router, modo, tau, solape = None, None, None, None, 0.0
                else:
                    b = candidatas(amp_rev, "knn", tarea, estr).iloc[0]
                    fam = b["fam"] if isinstance(b["fam"], dict) else json.loads(b["fam"])
                    entren = str(b["entrenamiento"])
                    if estr == "FC":
                        k_z, router, modo, tau = int(b["K"]), b["router"], str(b["inferencia"]).split("@")[0], _tau(b)
                        solape = float(entren.replace("solape", "")) if entren.startswith("solape") else 0.0
                    else:
                        k_z, router, modo, tau, solape = None, None, None, None, 0.0
                p = dict(MEJORES_FED[("knn", tarea)]["params"]); p.update(fam.get("params", {}))
                kk = int(p["k"])
                tipo = fam["tipo"]
                if tipo == "embedding":
                    q_bytes = int(str(RED_EMBEDDING[tarea].p["hidden"]).split("-")[-1]) * PUB_BYTES_RSSI
                else:
                    q_bytes = len(WAPS) * PUB_BYTES_RSSI

                def n_refs(mask_train):
                    """References held by each client in a zone (prototypes: one per reference position)."""
                    out = {}
                    for c in CLIENTES:
                        m = mask_train & (CLIENTE_TRAIN == c)
                        out[c] = int(len(np.unique(POS_TRAIN[m]))) if tipo == "prototipos" else int(m.sum())
                    return out

                def bajada(nr):
                    if tipo == "agregacion":
                        return sum(8 * dim for c, n in nr.items() if n > 0)
                    return sum(min(kk, n) * r_cand for c, n in nr.items() if n > 0)

                n_glob = n_refs(np.ones(len(idx["train"]), dtype=bool))
                nt = len(XS["test"])
                actual_q = (len(CLIENTES) * len(WAPS) * PUB_BYTES_RSSI +
                            (len(CLIENTES) * 8 * dim if tipo == "agregacion" else len(CLIENTES) * kk * r_cand))
                router_q_actual = router_q_real = 0.0
                if estr == "FG":
                    ncli = sum(n > 0 for n in n_glob.values())
                    cli_por_q = np.full(nt, float(ncli))
                    bytes_q = np.full(nt, float(ncli * q_bytes + bajada(n_glob)))
                    zonas_por_q = np.zeros(nt)
                else:
                    masks = mascaras_zona(k_z, solape)
                    con_modelo = [m.sum() >= MIN_MUESTRAS_CLUSTER for m in masks]
                    n_z = [n_refs(m) for m in masks]
                    P = router_proba(k_z, router)["test"]
                    if modo == "suave":
                        usadas = [set(np.flatnonzero(P[i] > 0).tolist()) for i in range(nt)]
                    else:
                        am = P.argmax(1)
                        usadas = [{int(am[i])} for i in range(nt)]
                        if modo == "umbral":
                            baja = P.max(1) < tau
                            usadas = [{-1} if baja[i] else u for i, u in enumerate(usadas)]
                    bytes_q, cli_por_q, zonas_por_q = np.zeros(nt), np.zeros(nt), np.zeros(nt)
                    for i, u in enumerate(usadas):
                        u = {(-1 if (z == -1 or not con_modelo[z]) else z) for z in u}
                        refs = [n_glob if z == -1 else n_z[z] for z in u]
                        cli = {c for nr in refs for c, n in nr.items() if n > 0}
                        bytes_q[i] = len(cli) * q_bytes + sum(bajada(nr) for nr in refs)
                        cli_por_q[i], zonas_por_q[i] = len(cli), len(u)
                    if router == "federado":
                        kr = router_proba(k_z, "federado")["k_router"]
                        router_q_actual = comm_router_knn_consulta_kb(kr) * 1e3
                        router_q_real = sum(len(WAPS) * PUB_BYTES_RSSI + min(kr, n) * 16 for n in N_CLI_TRAIN.values() if n > 0)
                        bytes_q = bytes_q + router_q_real
                filas3a.append({"bloque": "knn_consulta", "tarea": tarea, "conjunto": conjunto, "estrategia": estr,
                                "familia": tipo, "entrenamiento": entren, "K": k_z, "router": router, "inferencia": modo, "tau": tau,
                                "k_vecinos": kk, "bytes_consulta_enviada": q_bytes, "n_clientes_total": len(CLIENTES),
                                "clientes_participantes_media": float(cli_por_q.mean()), "clientes_participantes_min": float(cli_por_q.min()),
                                "zonas_consultadas_media": float(zonas_por_q.mean()),
                                "KB_consulta_real_media": float(bytes_q.mean() / 1e3), "KB_consulta_real_P95": float(np.percentile(bytes_q, 95) / 1e3),
                                "MB_test_real_total": float(bytes_q.sum() / 1e6),
                                "KB_consulta_actual": float((actual_q + router_q_actual) / 1e3),
                                "MB_test_actual_total": float(nt * (actual_q + router_q_actual) / 1e6),
                                "KB_router_federado_actual": router_q_actual / 1e3, "KB_router_federado_real": router_q_real / 1e3,
                                "n_test": nt})
    guardar_rev2(filas3a, "comunicacion_knn_real.csv")
    T_REV2["analisis3a_s"] = _t.perf_counter() - t0


# ---------------------------------------------------------------- 3b. cyclic XGBoost: real bytes of the booster per visit
class _RegistroXGB:
    """Wraps xgb.train: for every client visit it records the bytes of the booster received (before) and returned (after)."""
    def __init__(self, fmt="ubj"):
        self.fmt, self.reg, self._orig = fmt, [], None

    def __enter__(self):
        self._orig = xgb.train
        orig, fmt, reg = self._orig, self.fmt, self.reg

        def envoltorio(params, dtrain, num_boost_round=10, *a, **kw):
            prev = kw.get("xgb_model")
            antes = len(prev.save_raw(fmt)) if prev is not None else 0
            b = orig(params, dtrain, num_boost_round=num_boost_round, *a, **kw)
            reg.append((antes, len(b.save_raw(fmt))))
            return b
        xgb.train = envoltorio
        return self

    def __exit__(self, *a):
        xgb.train = self._orig


def bytes_ciclico(reg, n_clientes, n_salidas, mejor_ciclo, n_ciclos):
    llamadas_ciclo = n_clientes * n_salidas
    assert len(reg) == llamadas_ciclo * n_ciclos, (len(reg), llamadas_ciclo, n_ciclos)
    hasta = reg[:llamadas_ciclo * int(mejor_ciclo)]
    return (sum(a for a, _ in hasta), sum(d for _, d in hasta), sum(a + d for a, d in reg))


def fed_xgb_ref(impl, tarea):
    fam = fam_referencia("xgboost", tarea)
    if impl == "XGBCiclicoV":
        return fabrica_fed("xgboost", tarea, fam)
    return crear_modelo_fed("xgboost", tarea, MEJORES_FED[("xgboost", tarea)]["params"])


if "3" in REV2_PARTES and "xgboost" in MODELOS:
    t0 = _t.perf_counter()
    filas3b = []
    for tarea in TAREAS:
        clave, _ = CLAVE_SELECCION[tarea]
        n_sal = 2 if tarea == "coordenadas" else 1
        g7 = amp_rev[(amp_rev["modelo"] == "xgboost") & (amp_rev["tarea"] == tarea) &
                     (amp_rev["familia"] == familia_referencia("xgboost", tarea)) &
                     (amp_rev["entrenamiento"].fillna("global").isin(["base", "global"]))]
        # FG: section 20 implementation (XGBCiclicoV, the one behind comm_MB) and the original pipeline one (XGBCiclico)
        for impl in ("XGBCiclicoV", "XGBCiclico"):
            with _RegistroXGB() as R:
                with semilla_modelo(RANDOM_SEED):
                    m = fed_xgb_ref(impl, tarea)
                    m.fit(datos_clientes(tarea), XS["val"], Y[tarea]["val"])
            base = m.base if hasattr(m, "base") else m
            n_cli = len(datos_clientes(tarea))
            mc = base.mejor_ronda_
            env, dev_, tot = bytes_ciclico(R.reg, n_cli, n_sal, mc, FED_XGB_CICLOS)
            tam_final = sum(len(b.save_raw()) for b in base.boosters_)
            fila_g7 = g7[g7["estrategia"] == "FG"]
            ref = run_ref("xgboost", tarea, "FG")
            filas3b.append({"bloque": "xgb_ciclico", "tarea": tarea, "estrategia": "FG", "implementacion": impl, "K": None,
                            "n_modelos": 1, "clientes_por_modelo": n_cli, "ciclos": FED_XGB_CICLOS, "mejor_ciclo": mc,
                            "visitas_hasta_mejor": n_cli * mc, "visitas_total": n_cli * FED_XGB_CICLOS,
                            "MB_enviado_hasta_mejor": env / 1e6, "MB_devuelto_hasta_mejor": dev_ / 1e6,
                            "MB_real_hasta_mejor": (env + dev_) / 1e6, "MB_real_todos_ciclos": tot / 1e6,
                            "MB_actual_formula": n_cli * FED_XGB_CICLOS * tam_final / 1e6,
                            "comm_MB_G7": float(fila_g7["comm_MB"].iloc[0]) if len(fila_g7) else np.nan,
                            "tam_ensemble_final_MB": tam_final / 1e6,
                            "test_reproducido": metrica_err(tarea, errores(tarea, "test", m.predict(XS["test"]))),
                            "test_referencia_pipeline": ref["test"][clave],
                            "test_fila_seccion20": float(fila_g7[f"test_{clave}"].iloc[0]) if len(fila_g7) else np.nan,
                            "metrica": clave})
            del m
        # FC: reference K, central router, hard routing; one cyclic model per community
        k = k_ref("xgboost", tarea, "FC")
        rt = obtener_router(k)
        lab = CL_TRUE[k][idx["train"]]
        for impl in ("XGBCiclicoV", "XGBCiclico"):
            env_t = dev_t = tot_t = act_t = 0
            mods, n_cl, mcs = {}, [], []
            for cc in range(k):
                sel = lab == cc
                if sel.sum() < MIN_MUESTRAS_CLUSTER:
                    continue
                datos = datos_clientes(tarea, sel)
                vsel = rt["val"] == cc
                with _RegistroXGB() as R:
                    with semilla_modelo(RANDOM_SEED):
                        m = fed_xgb_ref(impl, tarea)
                        m.fit(datos, XS["val"][vsel], Y[tarea]["val"][vsel])
                mods[cc] = m
                base = m.base if hasattr(m, "base") else m
                if getattr(base, "boosters_", None) is None:            # single-floor community (constant predictor)
                    continue
                nc_ = len([d for d in datos if len(d[0]) > 0])
                e_, d_, t_ = bytes_ciclico(R.reg, nc_, n_sal, base.mejor_ronda_, FED_XGB_CICLOS)
                env_t += e_; dev_t += d_; tot_t += t_
                act_t += nc_ * FED_XGB_CICLOS * sum(len(b.save_raw()) for b in base.boosters_)
                n_cl.append(nc_); mcs.append(base.mejor_ronda_)
            glob = modelo_fg("xgboost", tarea, fam_referencia("xgboost", tarea)) if impl == "XGBCiclicoV" else obtener_modelo_fg("xgboost", tarea)
            pr, _ = predecir_por_comunidad(mods, tarea, XS["test"], rt["test"], lambda: glob)
            fila_g7 = g7[(g7["estrategia"] == "FC") & (g7["K"] == k) & (g7["router"] == "central") & (g7["inferencia"] == "duro")]
            ref = run_ref("xgboost", tarea, "FC")
            filas3b.append({"bloque": "xgb_ciclico", "tarea": tarea, "estrategia": "FC", "implementacion": impl, "K": k,
                            "n_modelos": len(n_cl), "clientes_por_modelo": float(np.mean(n_cl)), "ciclos": FED_XGB_CICLOS,
                            "mejor_ciclo": float(np.mean(mcs)), "visitas_hasta_mejor": int(sum(a * b for a, b in zip(n_cl, mcs))),
                            "visitas_total": int(sum(n_cl) * FED_XGB_CICLOS),
                            "MB_enviado_hasta_mejor": env_t / 1e6, "MB_devuelto_hasta_mejor": dev_t / 1e6,
                            "MB_real_hasta_mejor": (env_t + dev_t) / 1e6, "MB_real_todos_ciclos": tot_t / 1e6,
                            "MB_actual_formula": act_t / 1e6,
                            "comm_MB_G7": float(fila_g7["comm_MB"].iloc[0]) if len(fila_g7) else np.nan,
                            "test_reproducido": metrica_err(tarea, errores(tarea, "test", pr)),
                            "test_referencia_pipeline": ref["test"][clave],
                            "test_fila_seccion20": float(fila_g7[f"test_{clave}"].iloc[0]) if len(fila_g7) else np.nan,
                            "metrica": clave})
            del mods
            gc.collect()
        print(f"[3b] {tarea} done")
    guardar_rev2(filas3b, "comunicacion_xgb_real.csv")
    T_REV2["analisis3b_s"] = _t.perf_counter() - t0

# ---------------------------------------------------------------- extras
if "X" in REV2_PARTES:
    if PUB_DATASET == "TUJI" and os.path.exists(os.path.join(REV_DIR, "lodo.csv")):
        lodo = pd.read_csv(os.path.join(REV_DIR, "lodo.csv"))
        filas_x = []
        for _, r in lodo.iterrows():
            mte = DEV["test"] == str(r["dispositivo_excluido"])
            pr = PRED[(r["modelo"], r["tarea"], r["estrategia"], "referencia")][1]
            con = metricas_rev(r["tarea"], "test", pr[mte], mte)["RMSE"]
            filas_x.append({**r.drop(labels=["dataset"]).to_dict(), "RMSE_con_dispositivo": con,
                            "empeora_m": r["RMSE"] - con, "empeora_rel_%": 100 * (r["RMSE"] - con) / con})
        guardar_rev2(filas_x, "lodo_por_dispositivo.csv")
    if PUB_DATASET == "UJIIndoorLoc":
        filas_u = []
        for k in (3, 4):
            r = json.load(open(os.path.join(dir_runs, nombre_run("mlp", "planta", "FC", k) + ".json")))
            p = pd.read_csv(os.path.join(dir_pred, nombre_run("mlp", "planta", "FC", k) + ".csv.gz"))
            p = p[p["SPLIT"] == "test"]
            assert (p["ID"].to_numpy() == IDS["test"]).all()
            lab = CL_TRUE[k][idx["train"]]
            pisos = {c: sorted(map(int, set(Y_FLOOR[idx["train"]][lab == c]))) for c in range(k)}
            pisos_cli = {c: {cl: sorted(map(int, set(Y_FLOOR[idx["train"]][(lab == c) & (CLIENTE_TRAIN == cl)])))
                             for cl in CLIENTES if ((lab == c) & (CLIENTE_TRAIN == cl)).any()} for c in range(k)}
            yt = Y["planta"]["test"]
            err_r = p["cluster_pred"].to_numpy() != p["cluster_oracle"].to_numpy()
            err_p = p["pred_planta"].to_numpy().astype(int) != yt
            filas_u.append({"modelo": "mlp", "tarea": "planta", "estrategia": "FC", "K": k, "K_elegida": K_SEL[("mlp", "planta", "FC")],
                            "val_FDR": r["val"]["FDR"], "test_FDR": r["test"]["FDR"], "n_test": int(len(yt)),
                            "errores_ruteo_test": int(err_r.sum()), "errores_planta_test": int(err_p.sum()),
                            "errores_planta_con_ruteo_correcto": int((err_p & ~err_r).sum()),
                            "errores_planta_con_ruteo_erroneo": int((err_p & err_r).sum()),
                            "cobertura_test": r["test"].get("Cobertura"),
                            "plantas_por_comunidad": json.dumps({int(c): v for c, v in pisos.items()}),
                            "n_plantas_por_comunidad": json.dumps({int(c): len(v) for c, v in pisos.items()}),
                            "plantas_por_comunidad_y_cliente": json.dumps({int(c): v for c, v in pisos_cli.items()}),
                            "muestras_por_comunidad": json.dumps({int(c): int((lab == c).sum()) for c in range(k)})})
        guardar_rev2(filas_u, "uji_fc_mlp_planta_K3_K4.csv")

json.dump(T_REV2, open(os.path.join(REV2_DIR, "tiempos.json" if T_REV2 else "tiempos_extra.json"), "w"), indent=2)
print("Revision 2 done:", REV2_PARTES, T_REV2)
