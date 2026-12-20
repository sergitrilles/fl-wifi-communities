# ============================
# E4. Stability of the improvements over the local baselines on the D2 partitions (split seeds 7, 2024, 123, 999)
# ============================
# Runs in a D2 partition notebook after the definitions of sections 20 and 21 (nothing of section 20 is executed).
# The extended configuration selected with seed 42 (same family, training, overlap, router, inference, tau and K)
# is trained here, together with the local baselines (LOCAL-DEV; LOCAL-COM variants b and d, and the variant a
# that matches the reference FC of this partition). Paired bootstrap by test reference position, 10000 resamples, seed 42.
import time as _t
E4_DIR = os.path.join(directorio_resultados, "revision3_e4")
os.makedirs(E4_DIR, exist_ok=True)
E4_B, E4_SEMILLA_BOOT = 10000, 42
FAMS = json.load(open(os.environ["FAMS_JSON"]))[PUB_DATASET]
E4_COMBOS = {"TUJI": [("mlp", "coordenadas", "FG"), ("mlp", "coordenadas", "FC")],
             "UJIIndoorLoc": [("mlp", "coordenadas", "FC")]}[PUB_DATASET]
DEV = {s: df[COLUMNA_CLIENTE].astype(str).to_numpy()[idx[s]] for s in SPLITS}
SPLIT_SEED_E4 = int(os.environ.get("SPLIT_SEED", "42"))

_, INV4 = np.unique(GRUPO["test"], return_inverse=True)
G4 = INV4.max() + 1
W4 = np.random.default_rng(E4_SEMILLA_BOOT).multinomial(G4, np.full(G4, 1 / G4), size=E4_B).astype(float)
NN4 = W4 @ np.bincount(INV4, minlength=G4).astype(float)


def remuestreo4(tarea, pred):
    e = errores(tarea, "test", pred)
    if tarea == "coordenadas":
        return float(np.sqrt(np.mean(e ** 2))), np.sqrt((W4 @ np.bincount(INV4, e ** 2, minlength=G4)) / NN4)
    return float(np.mean(e)), (W4 @ np.bincount(INV4, e, minlength=G4)) / NN4


def resumen4(tarea, A, B_):
    esc = 1.0 if tarea == "coordenadas" else 100.0
    d = (A[1] - B_[1]) * esc
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"estimacion": (A[0] - B_[0]) * esc, "ic_inf": lo, "ic_sup": hi, "excluye_cero": bool(lo > 0 or hi < 0),
            "p_bootstrap": float(min(1.0, max(1.0 / E4_B, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))),
            "valor_federado": A[0], "valor_local": B_[0]}


def local_dev4(modelo, tarea, p):
    loc = {c: crear_modelo(modelo, tarea, p).fit(XS["train"][CLIENTE_TRAIN == c], Y[tarea]["train"][CLIENTE_TRAIN == c]) for c in CLIENTES}
    out = {}
    for s in ("val", "test"):
        pr = np.zeros((len(XS[s]), 2)) if tarea == "coordenadas" else np.zeros(len(XS[s]), dtype=int)
        for c in CLIENTES:
            sel = DEV[s] == c
            if sel.any():
                pr[sel] = loc[c].predict(XS[s][sel])
        out[s] = pr
    return out


def local_com4(modelo, tarea, p, k, pdev, router="central", modo="duro", tau=None, solape=0.0):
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
        resp = sin[np.arange(len(P)), P.argmax(1)]
        if modo == "umbral":
            resp = resp | (P.max(1) < tau)
        out[f"pct_respaldo_{s}"] = 100 * float((P * sin).sum(1).mean()) if modo == "suave" else 100 * float(resp.mean())
    out["router_acc_test"] = R["acc_test"]
    return out


t0 = _t.perf_counter()
filas = []
for modelo, tarea, estr in E4_COMBOS:
    clave, _ = CLAVE_SELECCION[tarea]
    cfg = FAMS[f"{modelo}|{tarea}|{estr}"]
    fam = cfg["fam"]
    p_cg = MEJORES[(modelo, tarea)]["params"]
    base = {"semilla_particion": SPLIT_SEED_E4, "modelo": modelo, "tarea": tarea, "metrica": clave}
    pdev = local_dev4(modelo, tarea, p_cg)
    if estr == "FG":
        with semilla_modelo(42):
            FG_CACHE.clear()
            m = modelo_fg(modelo, tarea, fam)
            pv, pt = m.predict(XS["val"]), m.predict(XS["test"])
        A = remuestreo4(tarea, pt)
        filas.append({**base, "comparacion": "FG_ampl-LOCAL-DEV", "variante_local": "-", "config": cfg["familia"],
                      "val_federado": metrica_err(tarea, errores(tarea, "val", pv)), "val_local": metrica_err(tarea, errores(tarea, "val", pdev["val"])),
                      **resumen4(tarea, A, remuestreo4(tarea, pdev["test"]))})
        rv, rt = predicciones_referencia(modelo, tarea, "FG")
        filas.append({**base, "comparacion": "FG_ref-LOCAL-DEV", "variante_local": "-", "config": "referencia D2",
                      "val_federado": metrica_err(tarea, errores(tarea, "val", rv)), "val_local": metrica_err(tarea, errores(tarea, "val", pdev["val"])),
                      **resumen4(tarea, remuestreo4(tarea, rt), remuestreo4(tarea, pdev["test"]))})
    else:
        ent = cfg["entrenamiento"]
        delta = float(ent.replace("solape", "")) if ent.startswith("solape") else 0.0
        k, router, modo, tau = int(cfg["K"]), cfg["router"], str(cfg["inferencia"]).split("@")[0], cfg["tau"]
        with semilla_modelo(42):
            FG_CACHE.clear()
            mods, glob, _, tam = entrenar_zonas_fed(modelo, tarea, fam, k, delta, ent == "ajuste_fino")
            pz = predicciones_por_zona(mods, glob, tarea)
        R = router_proba(k, router)
        pv = combinar(pz["val"], R["val"], tarea, modo, tau)
        pt = combinar(pz["test"], R["test"], tarea, modo, tau)
        A = remuestreo4(tarea, pt)
        cdesc = f"{cfg['familia']} | {ent} | K={k} {router}/{cfg['inferencia']}"
        for var, sol in (("b", 0.0), ("d", delta)):
            lc = local_com4(modelo, tarea, p_cg, k, pdev, router, modo, tau, sol)
            filas.append({**base, "comparacion": "FC_ampl-LOCAL-COM", "variante_local": var, "config": cdesc,
                          "val_federado": metrica_err(tarea, errores(tarea, "val", pv)), "val_local": metrica_err(tarea, errores(tarea, "val", lc["val"])),
                          "pct_respaldo_test_local": lc["pct_respaldo_test"], "router_acc_test": lc["router_acc_test"],
                          **resumen4(tarea, A, remuestreo4(tarea, lc["test"]))})
        # reference FC of this partition (K chosen on validation here) against LOCAL-COM a (same K, central hard)
        k_r = K_SEL.get((modelo, tarea, "FC"))
        rv, rt = predicciones_referencia(modelo, tarea, "FC")
        la = local_com4(modelo, tarea, p_cg, k_r, pdev, "central", "duro", None, 0.0)
        filas.append({**base, "comparacion": "FC_ref-LOCAL-COM", "variante_local": "a", "config": f"referencia D2 K={k_r}",
                      "val_federado": metrica_err(tarea, errores(tarea, "val", rv)), "val_local": metrica_err(tarea, errores(tarea, "val", la["val"])),
                      "pct_respaldo_test_local": la["pct_respaldo_test"], "router_acc_test": la["router_acc_test"],
                      **resumen4(tarea, remuestreo4(tarea, rt), remuestreo4(tarea, la["test"]))})
    print(f"[E4] {PUB_DATASET} s{SPLIT_SEED_E4} {modelo}/{tarea}/{estr} done ({(_t.perf_counter() - t0) / 60:.1f} min)", flush=True)
t = pd.DataFrame(filas)
t.insert(0, "dataset", PUB_DATASET)
t["t_total_s"] = _t.perf_counter() - t0
t.to_csv(os.path.join(E4_DIR, "estabilidad_locales.csv"), index=False)
t.to_csv("estabilidad_locales.csv", index=False)
print(t.to_string())
