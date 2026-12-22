# Diagnostic: UJI floor, LOCAL-COM with XGBoost
task_name, model_name = "floor", "xgboost"
p = BEST[(model_name, task_name)]["params"]
print("CG params:", p)
k = K_SEL[(model_name, task_name, "FC")]
rt = get_router(k)
lab = CL_TRUE[k][idx["train"]]
DEVt = df[COLUMN_CLIENT].astype(str).to_numpy()[idx["test"]]
rows = []
for cc in range(k):
    for c in CLIENTS:
        sel = (lab == cc) & (CLIENT_TRAIN == c)
        q = (rt["test"] == cc) & (DEVt == c)
        if not q.any():
            continue
        yq = Y[task_name]["test"][q]
        f = {"com": cc, "dev": c, "n_train": int(sel.sum()), "floors_train": sorted(map(int, set(Y[task_name]["train"][sel]))),
             "n_test": int(q.sum()), "floors_test": sorted(map(int, set(yq)))}
        if sel.sum() >= MIN_SAMPLES_CLUSTER:
            m = create_model(model_name, task_name, p).fit(XS["train"][sel], Y[task_name]["train"][sel])
            pr = m.predict(XS["test"][q])
            f["acc_xgb"] = float(np.mean(pr == yq))
            f["pred_distinct"] = sorted(map(int, set(pr)))
            mk = create_model("knn", task_name, BEST[("knn", task_name)]["params"]).fit(XS["train"][sel], Y[task_name]["train"][sel])
            f["acc_knn_same_group"] = float(np.mean(mk.predict(XS["test"][q]) == yq))
            for mcw in (1,):
                p2 = dict(p, min_child_weight=1)
                f["acc_xgb_mcw1"] = float(np.mean(create_model(model_name, task_name, p2).fit(XS["train"][sel], Y[task_name]["train"][sel]).predict(XS["test"][q]) == yq))
        rows.append(f)
diag = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(diag.to_string())
n = diag.n_test.sum(); cub = diag.acc_xgb.notna()
print("weighted acc xgb:", float((diag.acc_xgb[cub] * diag.n_test[cub]).sum() / diag.n_test[cub].sum()), "covered", diag.n_test[cub].sum(), "of", n)
print("weighted acc xgb mcw1:", float((diag.acc_xgb_mcw1[cub] * diag.n_test[cub]).sum() / diag.n_test[cub].sum()))
print("weighted acc knn:", float((diag.acc_knn_same_group[cub] * diag.n_test[cub]).sum() / diag.n_test[cub].sum()))
diag.to_csv(os.path.join(SEC22_DIR, "diag_localcom_uji_floor_xgb.csv"), index=False)
