# Additional analyses

Code and results of the analyses that go beyond the main notebooks:

- paired bootstrap between strategies, with Holm correction;
- local baselines (one model per device, or per device and community);
- FG with matched capacity;
- extra model seeds and extra train/validation/test partitions;
- leave one device out;
- measured communication of federated XGBoost and KNN.

Except for the extra partitions, every analysis is a cell added at the end of a dataset notebook. The notebook is run with `REUSE_RESULTS = True` on a copy of its results folder, so sections 1 to 21 are read from the results of the main run and the added cell sees all their variables.

## Running

First run the five notebooks as described in the main README, and keep their results folders. Then, in each dataset folder:

```
# section 22
python add_cells.py TUT.ipynb sec22_cell.py TUT_sec22.ipynb
jupyter nbconvert --to notebook --execute TUT_sec22.ipynb

# cells that run after the section 22 setup cell
python add_cells.py TUT_sec22.ipynb sec22_xgb_mcw1_cell.py TUT_mcw1.ipynb --after-setup
python add_cells.py TUT_sec22.ipynb sec23_cell.py TUT_sec23.ipynb --after-setup
python add_cells.py TUT_sec22.ipynb sec23b_cell.py TUT_sec23b.ipynb --after-setup
python add_cells.py TUT_sec22.ipynb sec24_cell.py TUT_sec24.ipynb --after-setup
SEC22_PARTS=none jupyter nbconvert --to notebook --execute TUT_sec23.ipynb    # and the same for the others
```

`SEC22_PARTS`, `SEC23_PARTS` and `SEC24_PARTS` choose which parts of each section run. The defaults are `G,F,B,A,D1,C,E`, `1,2,3,X` and `E1,E3,X`. With `SEC22_PARTS=none` only the setup of section 22 runs, which is what the later cells need. `sec22_diag_cell.py` is a diagnostic of XGBoost LOCAL-COM for UJIIndoorLoc floor and is added the same way.

Extra partitions (split seeds 7, 2024, 123 and 999):

```
python make_partition_notebook.py TUT.ipynb TUT_part.ipynb
SPLIT_SEED=7 TUNING_FROM=<results folder of the main run>/tuning jupyter nbconvert --to notebook --execute TUT_part.ipynb
```

The partition notebook keeps sections 1 to 19, uses the hyperparameters of the main run and chooses K again on validation. For the stability check of TUJI1 and UJIIndoorLoc, `make_stability_notebook.py` adds the definitions of sections 20 and 21 and `stability_cell.py` to a partition notebook; it reads the families chosen with seed 42 from the file given in `FAMS_JSON` (`results/sec24/chosen_families.json`).

Each cell writes to a folder inside the results folder of its notebook: `sec22/`, `sec23/`, `sec24/` and `sec24_stability/`. The per-dataset files are then joined on any machine:

```
python combine_sec23.py results/sec23/per_dataset results/sec23
python combine_sec24.py <folder with per_dataset/, stability_local_raw.csv and overlap_stability.csv> results results/sec24
python combine_sec23b.py results
python tables_10000.py results results/sec24
python extra_tables.py results
python count_positions.py TUT.ipynb TUT_positions.csv    # Table I, needs only the original data
```

The final run trained the MLPs on an RTX 5090 and these analyses used an RTX 4070 Ti SUPER, with the same software versions. This only matters for the parts that retrain MLPs, because GPU training is not bit-for-bit deterministic.

## Statistical procedure

All comparisons are paired and use the test set. Test fingerprints are grouped by reference position, and the positions are resampled with replacement (multinomial weights, seed 42). RMSE is recomputed from the weighted squared errors, and FDR from the weighted hits.

- Section 22 uses 2000 resamples; sections 23, 23b and 24 use 10000.
- Intervals are 95% percentile intervals.
- The two-sided p-value is `2 min(P(d <= 0), P(d >= 0))`, with a lower bound of one over the number of resamples.
- Differences are the first term minus the second. For coordinates (RMSE, metres) a negative value means the first term is better; for floor (FDR, percentage points) a positive value does.
- Holm uses α = 0.05.

The local baselines come in five variants:

- **(a)** at the reference K with the hard central router; XGBoost uses `min_child_weight = 1`;
- **(b)** LOCAL-COM with the same K, router, inference rule and τ as the extended FC, with LOCAL-DEV as the fallback model;
- **(c)** local hyperparameters chosen on validation from a small grid: for KNN, k in {1, 3, 5, 7, 11}, p in {1, 2} and uniform or distance weights (20 combinations, against 36 in the reference search); for XGBoost, 16 combinations of depth, `min_child_weight`, number of trees and learning rate; for the MLP, 4 combinations of hidden layers and learning rate;
- **(d)** as (b), but each (community, device) model is trained on the overlapped zone of the extended FC;
- **(e)** as (d), with one local configuration chosen on validation from the grid of (c) plus a configuration that mirrors the extended FC.

Holm families:

- **(i)** each comparison, configuration and task, across datasets and models;
- **(ii)** CC−CG, FC−FG and FG−CG of the extended configuration together;
- **(iii)** FC−FG, CC−CG, FG−LOCAL-DEV and FC−LOCAL-COM of the reference configuration together (`iii_mcw1`: the same with the XGBoost baselines that use `min_child_weight = 1`).

## Results

The top-level files of each folder join the five datasets (column `dataset`); `per_dataset/` and the dataset folders keep the files written by each notebook.

### `results/sec22` (2000 resamples)

| File | Content |
|---|---|
| `checks_G.csv` | Unrounded test metrics of every cell of Table II, next to the Table S6 value. For CC and FC also the share of queries answered by the global fallback model, the communities without a model and the clients per community. |
| `routers_comparison.csv` | For each FC combination, the best result with each router family (central, fully federated, each federated router, oracle). |
| `communication_xgb_G7.csv` | Training traffic (MB) of the reference XGBoost FG and FC. |
| `extended_selection.csv` | The configuration chosen on validation for every cell of Table S6. |
| `baselines.csv` | LOCAL-DEV, LOCAL-COM, the centroid or majority floor of the routed community, and a global Extra Trees model. |
| `baselines_xgb_mcw1.csv`, `bootstrap_baselines_xgb_mcw1.csv` | XGBoost LOCAL-DEV and LOCAL-COM with `min_child_weight = 1`, and their bootstrap against FG and FC. |
| `bootstrap_strategies.csv` | CC−CG, FC−FG, FC−CC, FG−CG, FC−LOCAL-COM, FG−LOCAL-DEV and I = (FC−FG)−(CC−CG), for the reference and extended configurations. |
| `cg_seeds.csv` | CG with model seeds 42, 7 and 2024 on the fixed partition. |
| `fg_capacity.csv`, `curves_fg_xgb.csv` | FG with matched capacity, and the loss curves of XGBoost FG for SODIndoorLoc and UJIIndoorLoc. |
| `lodo.csv` | Leave one device out (TUJI1 and TUT, coordinates). |
| `partitions/`, `partitions_detail.csv`, `partitions.csv` | Results of each extra partition at its chosen K, and mean and SD over the five partitions. |
| `UJIIndoorLoc/diag_localcom_uji_floor_xgb.csv` | Diagnostic of XGBoost LOCAL-COM for UJIIndoorLoc floor. |

### `results/sec23` (sections 23 and 23b, 10000 resamples)

| File | Content |
|---|---|
| `bootstrap_extended_local.csv`, `grid_local_validation.csv` | Extended FG and FC against the local baselines, variants (a) to (c), and the grid of (c). |
| `bootstrap_10000.csv` | The section 22 bootstrap with 10000 resamples. |
| `bootstrap_10000_holm.csv`, `bootstrap_10000_holm_summary.csv` | Holm correction on families (i) to (iii), with nominal and Holm counts per family. |
| `communication_knn_real.csv`, `communication_xgb_real.csv`, `communication_real.csv` | Measured traffic of federated KNN (per query) and cyclic XGBoost (serialised booster at each client visit). |
| `lodo_per_device.csv` | TUJI1 leave one device out, per excluded device. |
| `uji_fc_mlp_floor_K3_K4.csv` | UJIIndoorLoc FC MLP floor at K = 3 and 4. |
| `bootstrap_extended_vs_reference.csv` | Extended against reference configuration of the same strategy, with Holm per strategy and over the three strategies. The `*_pub2000` columns repeat the values of `paper/statistics_per_combination.csv` (2000 resamples). |
| `counts_in_text.csv` | Nominal and Holm counts behind specific statements in the paper; `detail` lists the tests and their p-values. |
| `times.json` | Run time per block. |

### `results/sec24` (10000 resamples)

| File | Content |
|---|---|
| `bootstrap_local_d_e.csv`, `grid_local_e.csv` | Extended FC against LOCAL-COM variants (b), (d) and (e), with (a) and (c) for reference, and the grid of (e). |
| `tables_10000.csv`, `changes_2000_to_10000.csv` | Every cell of Tables II and III and supplement Tables S1–S4 and S6 that can carry an asterisk, with 2000 and 10000 resamples, and the contrasts whose classification changes. |
| `lodo_refitted.csv`, `lodo_router_K.csv` | Leave one device out with the standardisation and K-means refitted without the device, and router accuracy on that device. |
| `stability_local.csv`, `overlap_stability.csv`, `chosen_families.json` | The favourable comparisons with the local baselines repeated on the extra partitions; the seed-42 row repeats the procedure on the original partition as a check. |
| `seeds_ddof1.csv`, `extra_iii_seeds_ddof1.csv`, `extra_iii_threshold_per_seed.txt` | Standard deviation across seeds with `ddof = 0` and `ddof = 1`. When the chosen configuration uses threshold inference, τ is chosen again in each seed and seeds where it changed are dropped, so eight extended configurations have fewer than three seeds. |
| `extra_i_sod_knn_fc_fg_extended.csv`, `extra_ii_fg_capacity_trees.csv` | SODIndoorLoc KNN extended FC − FG with its Holm p-value, and trees per output of matched-capacity XGBoost FG. |
| `positions_table1.csv` | Fingerprints and distinct positions in each partition (Table I). |
| `times.json` | Run time per block. |
