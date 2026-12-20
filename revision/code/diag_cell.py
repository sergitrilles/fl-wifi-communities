# Diagnostic: UJI floor, LOCAL-COM with XGBoost
tarea, modelo = "planta", "xgboost"
p = MEJORES[(modelo, tarea)]["params"]
print("CG params:", p)
k = K_SEL[(modelo, tarea, "FC")]
rt = obtener_router(k)
lab = CL_TRUE[k][idx["train"]]
DEVt = df[COLUMNA_CLIENTE].astype(str).to_numpy()[idx["test"]]
filas = []
for cc in range(k):
    for c in CLIENTES:
        sel = (lab == cc) & (CLIENTE_TRAIN == c)
        q = (rt["test"] == cc) & (DEVt == c)
        if not q.any():
            continue
        yq = Y[tarea]["test"][q]
        f = {"com": cc, "dev": c, "n_train": int(sel.sum()), "pisos_train": sorted(map(int, set(Y[tarea]["train"][sel]))),
             "n_test": int(q.sum()), "pisos_test": sorted(map(int, set(yq)))}
        if sel.sum() >= MIN_MUESTRAS_CLUSTER:
            m = crear_modelo(modelo, tarea, p).fit(XS["train"][sel], Y[tarea]["train"][sel])
            pr = m.predict(XS["test"][q])
            f["acc_xgb"] = float(np.mean(pr == yq))
            f["pred_distintas"] = sorted(map(int, set(pr)))
            mk = crear_modelo("knn", tarea, MEJORES[("knn", tarea)]["params"]).fit(XS["train"][sel], Y[tarea]["train"][sel])
            f["acc_knn_mismo_grupo"] = float(np.mean(mk.predict(XS["test"][q]) == yq))
            for mcw in (1,):
                p2 = dict(p, min_child_weight=1)
                f["acc_xgb_mcw1"] = float(np.mean(crear_modelo(modelo, tarea, p2).fit(XS["train"][sel], Y[tarea]["train"][sel]).predict(XS["test"][q]) == yq))
        filas.append(f)
diag = pd.DataFrame(filas)
pd.set_option("display.width", 250)
print(diag.to_string())
n = diag.n_test.sum(); cub = diag.acc_xgb.notna()
print("weighted acc xgb:", float((diag.acc_xgb[cub] * diag.n_test[cub]).sum() / diag.n_test[cub].sum()), "covered", diag.n_test[cub].sum(), "of", n)
print("weighted acc xgb mcw1:", float((diag.acc_xgb_mcw1[cub] * diag.n_test[cub]).sum() / diag.n_test[cub].sum()))
print("weighted acc knn:", float((diag.acc_knn_mismo_grupo[cub] * diag.n_test[cub]).sum() / diag.n_test[cub].sum()))
diag.to_csv(os.path.join(REV_DIR, "diag_localcom_uji_planta_xgb.csv"), index=False)
