# Additional analyses for the revision

This folder has the code and results of the analyses run after the first submission:
- paired bootstrap between strategies;
- local baselines;
- matched-capacity FG;
- extra model seeds and partitions;
- leave one device out;
- multiple-comparison correction;
- measured communication;
- local baselines with the same community overlap, leave one device out with refitted preprocessing, and the stability of the gains over the local baselines on other partitions (section 24).

Only the extra partitions rerun the reference pipeline. Every other analysis adds cells at the end of the dataset notebooks and reuses the cached results of the final run.

## How the analyses were run

The notebooks of the final run were run again with `REUTILIZAR_RESULTADOS = True` on a copy of the final results. Sections 1 to 21 are read from the cache and give the same numbers. These are the notebooks in `../notebooks` as they were before commit f7bbce9, which only changes how section 20 lists its candidates.

Extra cells are then appended:

1. **Section 22** (`revision_cell.py`).
   - `build_rev.py` appends the cell to a notebook, and `rev_all.sh` runs the five datasets in parallel.
   - The cell first collects the validation and test predictions of every strategy, for two configurations: the reference one (Table II) and the extended one chosen on validation (Table VI).
   - `REV_PARTES` sets which parts run (default `G,F,B,A,D1,C,E`).
2. **XGBoost local baselines with `min_child_weight = 1`** (`mcw_cell.py`, run by `mcw_all.sh`). With the CG hyperparameters, XGBoost cannot split on the small local training sets. `diag_cell.py` is a diagnostic of LOCAL-COM for UJIIndoorLoc floor.
3. **Other partitions** (`build_d2.py`, `d2_all.sh`).
   - The reference pipeline runs again on four more grouped partitions, with split seeds 7, 2024, 123 and 999. That covers communities, routers and the K sweep for CG, FG, CC and FC.
   - It reuses the seed-42 hyperparameters and chooses K again on validation.
   - Sections 20 and 21 are not run.
4. **Sections 23 and 23b** (`rev2_cell.py` and `rev2b_cell.py`).
   - `rev2_all.sh` copies the section 22 folders and keeps each notebook up to the section 22 setup cell. It then appends one of these two cells and runs it with `REV_PARTES=none`, so that only the setup of section 22 is repeated.
   - To run 23b instead of 23, set `CELL=rev2b_cell.py SUF=rev2b`.
   - `REV2_PARTES` sets which parts of section 23 run (default `1,2,3,X`).
5. **Combination**, on a local machine.
   - `combinar_holm.py` joins the per-dataset files of section 23 and adds the Holm corrections.
   - `recuentos_frases.py` does the same for section 23b and computes the counts quoted in the text. It takes LOCAL-COM variant (d) from section 24, so it runs after `combinar_rev3.py`.
6. **Section 24** (`rev3_cell.py`, run by `rev3_all.sh` on a copy of the section 23 folders, with `REV_PARTES=none`).
   - E1: LOCAL-COM variants (d) and (e) against the extended FC (see below).
   - E3: leave one device out, refitting the RSSI standardisation and the K-means communities without the excluded device.
   - X: standard deviation across seeds with `ddof = 1`, and the families chosen with seed 42 (`familias_elegidas.json`, used by E4).
   - `REV3_PARTES` sets which parts run (default `E1,E3,X`).
7. **Stability on the other partitions** (E4: `build_e4.py`, `e4_cell.py`, `e4_all.sh`).
   - Each D2 partition notebook of TUJI1 and UJIIndoorLoc gets the definitions of sections 20 and 21 (with `EJECUTAR_AMPLIACIONES` and `EJECUTAR_PUBLICACION` set to `False`) and the E4 cell.
   - The cell trains the extended configuration chosen with seed 42 and its local baselines in that partition, and bootstraps them.
8. **Section 24 combination**, on a local machine.
   - `e2_tablas_10000.py` puts the 10000-resample version of every contrast marked or counted in the paper next to its 2000-resample version (E2). It only reads existing CSV files.
   - `combinar_rev3.py` joins the per-dataset files.
   - `extras_rev3.py` computes the small extra tables.
9. **Reference positions** (`contar_posiciones.py`). It runs the preparation cells of a notebook and counts the distinct positions in each partition (Table I). Nothing is trained.

The shell scripts expect the layout we had on our server. Change the paths to match yours:
- `~/IndoorFL/run3/<dataset>`, with the final run;
- `~/IndoorFL/rev`, `~/IndoorFL/rev2`, `~/IndoorFL/rev3` and `~/IndoorFL/rev_d2` (the D2 partitions);
- a virtual environment in `~/IndoorFL/venv_skl`;
- a Jupyter kernel called `skl110`.

The environment is the one in the main README: Python 3.12.3, scikit-learn 1.10.0, XGBoost 2.1.3 and PyTorch 2.7. The final run trained the MLPs on an RTX 5090; these analyses used an RTX 4070 Ti SUPER. This only matters for the parts that retrain MLPs (C, D1, D2, E and the local baselines), because GPU training is not bit-for-bit deterministic.

To reproduce, first run the five notebooks as described in the main README. Then:

```
# section 22 (results/revision)
python code/build_rev.py <dataset>.ipynb code/revision_cell.py <dataset>_rev.ipynb    # in each dataset folder
bash code/rev_all.sh
bash code/mcw_all.sh
bash code/d2_all.sh

# sections 23 and 23b (results/revision2)
bash code/rev2_all.sh
CELL=rev2b_cell.py SUF=rev2b bash code/rev2_all.sh

# copy each <results folder>/revision2/*.csv into results/revision2/por_dataset/<dataset>/, then
python code/combinar_holm.py results/revision2/por_dataset results/revision2

# section 24 (results/revision3)
bash code/rev3_all.sh
# merge rev3/<dataset>/.../revision3/familias_elegidas.json into ~/IndoorFL/rev3/familias_elegidas.json ({dataset: {...}}), then
bash code/e4_all.sh
# with the per-dataset files in <resumen>/por_dataset/<dataset>/, the joined E4 file and solape_e4.csv in <resumen>:
python code/combinar_rev3.py <resumen> results results/revision3
python code/recuentos_frases.py results
python code/e2_tablas_10000.py results results/revision3
python code/extras_rev3.py results

# reference positions of Table I, from a folder with dataset/ inside
python code/contar_posiciones.py <dataset>.ipynb <dataset>.csv
```

Section 22 writes to `<results folder>/revision/`. Sections 23 and 23b write to `<results folder>/revision2/`. Section 24 writes to `<results folder>/revision3/`, and E4 to `revision3_e4/` in the results folder of each partition. The results folder is the one named in the main README, for example `results/TUT/pipeline_integrado/bc2d9957bd94ece0`.

## Statistical procedure

All comparisons are paired and use the test set. Test fingerprints are grouped by reference position, and the positions are resampled with replacement (multinomial weights, seed 42). RMSE is recomputed from the weighted squared errors, and FDR from the weighted hits.

- Section 22 used 2000 resamples; sections 23, 23b and 24 use 10000.
- Intervals are 95% percentile intervals.
- The two-sided p-value is `2 min(P(d <= 0), P(d >= 0))`, with a lower bound of one over the number of resamples.
- Differences are the first term minus the second term:
  - coordinates (RMSE, metres): a negative value means the first term is better;
  - floor detection (FDR, percentage points): a positive value means the first term is better.
- The Holm correction uses α = 0.05.

## Files

### `results/revision` (section 22, 2000 resamples)

Each dataset folder has the files of that dataset. The files at the top level join the five datasets (column `dataset`).

| File | Content |
|---|---|
| `comprobaciones_G.csv` | Unrounded test metrics of every cell of Table II (RMSE, ME, median, P90, P95, FDR), next to the Table VI value. For CC and FC it also gives the share of queries answered by the global fallback model, the communities without a model and the clients per community. |
| `routers_comparacion.csv` | For each FC combination, the best result with each router family, and its change against the central router. The families are central, fully federated, each federated router separately, and oracle. |
| `comunicacion_xgb_G7.csv` | Training traffic (MB) of the reference XGBoost FG and FC, with the best cycle and the number of community models. |
| `ampliada_seleccion.csv` | The configuration chosen on validation for every cell of Table VI: family and parameters, training variant, router, inference rule, τ, K, validation and test values, and MB. |
| `lineas_base.csv` | Baselines: LOCAL-DEV (one model per device); LOCAL-COM (one model per device and community); the centroid or majority floor of the routed community; a global Extra Trees model. |
| `lineas_base_xgb_mcw1.csv`, `bootstrap_lineas_base_xgb_mcw1.csv` | XGBoost LOCAL-DEV and LOCAL-COM with `min_child_weight = 1`, and their bootstrap against FG and FC. |
| `UJIIndoorLoc/diag_localcom_uji_planta_xgb.csv` | Diagnostic of XGBoost LOCAL-COM for UJIIndoorLoc floor, per community and device. |
| `bootstrap_estrategias.csv` | Bootstrap of CC−CG, FC−FG, FC−CC, FG−CG, FC−LOCAL-COM, FG−LOCAL-DEV and the interaction I = (FC−FG)−(CC−CG). It covers the reference (`referencia`) and the extended (`ampliada`) configurations, in absolute and relative terms. |
| `cg_semillas.csv` | CG with model seeds 42, 7 and 2024 on the fixed partition (KNN is deterministic). |
| `fg_capacidad.csv`, `curvas_fg_xgb.csv` | FG with matched capacity, and the validation and test loss curves of XGBoost FG for SODIndoorLoc and UJIIndoorLoc. For matched capacity, XGBoost runs enough cycles for its number of trees to match CG, and the MLP runs 120 FedAvg rounds. |
| `lodo.csv` | Leave one device out (TUJI1 and TUT, coordinates). Models are trained and validated without one device and tested only on that device. |
| `D2/<dataset>_s<seed>/` | Summary of each extra partition and the K chosen on validation. |
| `particiones_detalle.csv`, `particiones.csv` | Test metrics of each of the five partitions at the chosen K. Mean and SD per strategy, and the number of partitions where CC beats CG, FC beats FG and FC beats CC. |

### `results/revision2` (sections 23 and 23b, 10000 resamples)

`por_dataset/<dataset>/` keeps the files written by each notebook. The top-level files join them.

| File | Content |
|---|---|
| `bootstrap_ampliada_locales.csv`, `rejilla_locales_validacion.csv` | Extended FG and FC against the local baselines, with three variants of the baseline (see below). The grid of variant (c) is in the second file. FG−LOCAL-DEV has no variant (b), because LOCAL-DEV does not depend on K. |
| `bootstrap_10000.csv` | The section 22 bootstrap again, with 10000 resamples. The point estimates are the same. |
| `bootstrap_10000_holm.csv`, `bootstrap_10000_holm_resumen.csv` | Holm correction on three families of tests (see below). Coordinates and floor are always corrected separately. The summary gives nominal and Holm counts per family. |
| `comunicacion_knn_real.csv` | Federated KNN: bytes actually exchanged per query. This counts the query sent to each participating client, the candidates each client returns, and the router traffic. |
| `comunicacion_xgb_real.csv` | Cyclic XGBoost: size of the serialised booster (UBJ) at every client visit, measured while retraining the reference model. |
| `comunicacion_real.csv`, `tiempos.json` | The two communication tables together, and the run time per block. |
| `lodo_por_dispositivo.csv` | TUJI1 leave one device out: error on each excluded device. |
| `uji_fc_mlp_planta_K3_K4.csv` | UJIIndoorLoc FC MLP floor at K = 3 and K = 4, with routing errors and floor errors. |
| `bootstrap_ampliada_vs_referencia.csv` | The extended configuration against the reference configuration of the same strategy (FG, CC, FC). Holm is applied per strategy (15 tests in coordinates, 9 in floor) and over the three strategies together (45 and 27). See the note below. |
| `recuentos_frases.csv` | Nominal and Holm counts, in favour and against, for the groups of tests behind specific statements in the paper. Each row lists its tests and their p-values in `detalle`. The extended FC is compared with LOCAL-COM variant (d) of section 24. |

The three variants of the local baseline:
- **(a)** the section 22 baseline, at the reference K with the hard central router. XGBoost uses `min_child_weight = 1`.
- **(b)** LOCAL-COM with the same K, router, inference rule and τ as the extended FC. LOCAL-DEV plays the role of the global model.
- **(c)** local hyperparameters chosen on validation from a small grid.

The three Holm families:
- **(i)** each comparison, set and task, across datasets and models;
- **(ii)** CC−CG, FC−FG and FG−CG of the extended set together;
- **(iii)** FC−FG, CC−CG, FG−LOCAL-DEV and FC−LOCAL-COM of the reference set together. `iii_mcw1` is the same family with the XGBoost baselines that use `min_child_weight = 1`.

The point estimates in `bootstrap_ampliada_vs_referencia.csv` match `dif_test` in `publicacion/estadistica_por_combinacion.csv`. The columns `*_pub2000` hold the values from that file, which used 2000 resamples.

### `results/revision3` (section 24, 10000 resamples)

`por_dataset/<dataset>/` keeps the files written by each notebook. The top-level files join them.

| File | Content |
|---|---|
| `bootstrap_locales_d_e.csv`, `rejilla_locales_e.csv` | E1. Extended FC against LOCAL-COM, variants (b), (d) and (e), with variants (a) and (c) of section 23 for reference. `pct_respaldo_test` is the share of test queries answered by the LOCAL-DEV fallback. The grid of (e) is in the second file. |
| `tablas_10000.csv` | E2. Every cell of Tables II, III and VI and supplement tables S1–S4 that carries or can carry an asterisk: estimate, interval and p with 10000 resamples, the interval with 2000, and the asterisk with both. |
| `cambios_2000_a_10000.csv` | E2. Every contrast whose classification (interval excludes zero) changes between 2000 and 10000 resamples, and where it appears in the paper. |
| `lodo_reajustado.csv`, `lodo_router_K.csv` | E3. Leave one device out with the standardisation and the K-means refitted without the device, next to the section 22 values. Router accuracy on the excluded device, and for TUJI1 device 5 at K = 2, 4 and 7, before and after refitting, with the adjusted Rand index between the two partitions. |
| `estabilidad_locales.csv`, `solape_e4.csv`, `familias_elegidas.json` | E4. The three favourable comparisons with the local baselines on the partitions with split seeds 7, 2024, 123 and 999. The reference FG and FC are included too. The seed-42 row repeats the procedure on the original partition as a check. `solape_e4.csv` gives the fingerprints that the overlap adds in each partition. |
| `extra_i_sod_knn_fc_fg_ampliada.csv` | SODIndoorLoc KNN coordinates, extended FC − extended FG, with its Holm p-value in its family of 15. |
| `extra_ii_fg_capacidad_arboles.csv` | Matched-capacity XGBoost FG: trees per output at the chosen cycle against the maximum. |
| `extra_iii_semillas_ddof1.csv`, `semillas_ddof1.csv`, `extra_iii_umbral_por_semilla.txt` | Standard deviation across seeds with `ddof = 0` and `ddof = 1`: CG, the reference-equivalent configurations and the chosen extended configurations. The text file gives the eight chosen threshold configurations with their τ chosen again in each seed. |
| `posiciones_tabla1.csv` | Fingerprints, distinct horizontal positions (`posiciones_xy_*`) and distinct positions with floor (`posiciones_planta_xy_*`) in train, validation and test, and horizontal positions shared between partitions on different floors. Coordinates are rounded to 3 decimals. |
| `tiempos.json` | Run time per block. |

The two new LOCAL-COM variants:
- **(d)** as (b), but each (community, device) model is trained on the overlapped zone of the extended FC (same δ). If the extended FC uses no overlap, or uses fine-tuning, (d) equals (b).
- **(e)** as (d), with one local configuration chosen on validation. The candidates are the grid of (c) plus a configuration that mirrors the extended FC: the layers and learning rate of the federated MLP, the k/p/weights of the federated KNN, or CG with `min_child_weight = 1` for XGBoost.

Note on the seed repetitions: when the chosen configuration uses threshold inference, each repeated seed chooses τ again on validation. The repetition only keeps the rows with exactly the same `umbral@τ` label, so seeds where τ changed are dropped. Eight chosen extended configurations therefore have fewer than three seeds. No reference configuration is affected.

## Code

| File | Use |
|---|---|
| `revision_cell.py` | Section 22: prediction cache, checks (G), extended selection (F), baselines (B), bootstrap (A), CG seeds (D1), matched-capacity FG (C), leave one device out (E). |
| `build_rev.py`, `rev_all.sh` | Append section 22 to a notebook and run the five datasets. |
| `mcw_cell.py`, `mcw_all.sh` | XGBoost local baselines with `min_child_weight = 1`, and their bootstrap. |
| `diag_cell.py` | Diagnostic of XGBoost LOCAL-COM for UJIIndoorLoc floor. |
| `build_d2.py`, `d2_all.sh` | Run the reference pipeline on four more partitions. |
| `rev2_cell.py` | Section 23: local baselines, 10000-resample bootstrap, measured communication and extras. |
| `rev2b_cell.py` | Section 23b: extended configuration against the reference of the same strategy. |
| `rev2_all.sh` | Run a section 23 cell on the five datasets. |
| `combinar_holm.py` | Join the section 23 files and add the Holm corrections. |
| `recuentos_frases.py` | Join the section 23b files, add the Holm corrections and compute the counts. |
| `rev3_cell.py`, `rev3_all.sh` | Section 24: LOCAL-COM variants (d) and (e) (E1), leave one device out with refitted preprocessing (E3), and seeds and chosen families (X). |
| `build_e4.py`, `e4_cell.py`, `e4_all.sh` | E4: the extended configuration and its local baselines on the other partitions. |
| `e2_tablas_10000.py` | E2: Tables II, III, VI and S1–S4 with 10000 resamples, and the classification changes. |
| `combinar_rev3.py`, `extras_rev3.py` | Join the section 24 files and compute the extra tables. |
| `contar_posiciones.py` | Count the reference positions of each partition (Table I). |

Variable, column and file names are in Spanish, as in the main notebooks:
- `coordenadas` = coordinates, `planta` = floor;
- `ampliada` = extended, `referencia` = reference;
- `estimacion` = estimate;
- `a_favor` / `en_contra` = in favour / against.
