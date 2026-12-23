# Spatial communities and federated learning for Wi-Fi fingerprinting

Code and results for the paper *Federated and Cluster-Aware Wi-Fi Fingerprinting: Spatial Communities for Indoor Localization With Heterogeneous Devices*, submitted to IEEE Sensors Journal.

Four ways of training a Wi-Fi fingerprinting model are compared:

| | one global model | one model per spatial community |
|---|---|---|
| **centralised** (pooled data) | CG | CC |
| **federated** (one client per device) | FG | FC |

Communities come from K-means on the training reference positions (K = 2..10). An Extra Trees router assigns each query to a community, and K is chosen on validation. Each strategy is run with KNN, XGBoost and an MLP on five public datasets, for horizontal position and, where the subset has more than one floor, floor detection.

## Contents

```
notebooks/   one notebook per dataset (preparation, training, evaluation)
results/     outputs of the runs reported in the paper
scripts/     build the paper tables from results/
analyses/    additional analyses: bootstrap tests, local baselines, other partitions (see analyses/README.md)
```

Each notebook does everything for its dataset: it reads the original files, selects the subset, makes the train/validation/test split, fits the communities, tunes and trains the models, and writes the tables. Section 20 (extended search of federated and routing variants) and section 21 (analyses in the discussion) can be switched off with `RUN_EXTENDED = False` and `RUN_PAPER = False`.

## Data

The datasets are not included. Download them from the original sources and put the files in `notebooks/dataset/`. Subfolders are fine, except for TUT, whose files must sit directly in `dataset/`.

| Dataset | Files used | Source |
|---|---|---|
| TUT | `Training_*_21Aug17.csv`, `Test_*_21Aug17.csv` (rss, coordinates, device, date) | Lohan et al. (2017), [doi:10.3390/data2040032](https://doi.org/10.3390/data2040032); data: [doi:10.5281/zenodo.889797](https://doi.org/10.5281/zenodo.889797) |
| TUJI1 | `RSS_training.csv`, `Coordinates_training.csv`, `RSS_testing.csv`, `Coordinates_testing.csv` | Klus et al. (2024), [doi:10.1016/j.dib.2024.110356](https://doi.org/10.1016/j.dib.2024.110356); data: [doi:10.5281/zenodo.7641701](https://doi.org/10.5281/zenodo.7641701) |
| UJIIndoorLoc | `trainingData.csv`, `validationData.csv` | Torres-Sospedra et al. (2014), IPIN 2014; data: [doi:10.24432/C5MS59](https://doi.org/10.24432/C5MS59) |
| SODIndoorLoc | `Training_HCXY_All_30.csv`, `Testing_HCXY_All.csv` | Bi et al. (2022), [doi:10.1186/s43020-022-00086-y](https://doi.org/10.1186/s43020-022-00086-y); data: [github.com/renwudao24/SODIndoorLoc](https://github.com/renwudao24/SODIndoorLoc) |
| DLULIB | `DLULIB.zip`, or `Training_DLULIB_Floor{1,2}_All_20.xlsx` and `Testing_DLULIB_Floor{1,2}.xlsx` | Nguyen-Huu et al. (2026), [doi:10.1016/j.dib.2026.113292](https://doi.org/10.1016/j.dib.2026.113292); data: [zenodo.org/records/19434712](https://zenodo.org/records/19434712) |

`paper/check_files.csv` in each results folder lists the size and the first digits of the SHA-256 of every input file. The full hashes are in `data_checksums.sha256`, so you can check that you have the same versions.

Subsets (see the paper for details):

- TUT: the five devices with most fingerprints, five floors.
- TUJI1: all fingerprints, one floor. The notebook, the analysis files and the `dataset` column of the CSV files call it `TUJI`; the results folder is `results/TUJI1/`.
- UJIIndoorLoc: building 1, floors 0 and 1, devices 6, 7, 13, 14 and 17, duplicates removed, coordinates projected to UTM 30N.
- SODIndoorLoc: HCXY building, raw acquisitions.
- DLULIB: floors 1 and 2, five phone models.

## Environment

The runs in the paper used Python 3.12.3 on Linux, with scikit-learn 1.10.0, XGBoost 2.1.3, Optuna 5.1.0 and PyTorch 2.7 (CUDA 12.8). The MLPs were trained on an NVIDIA RTX 5090 and XGBoost on CPU. `requirements.txt` pins the versions of the other packages too.

```
conda env create -f environment.yml
conda activate fl-wifi
```

or `pip install -r requirements.txt` in a Python 3.12 environment. Install the PyTorch build that matches your CUDA version to train the MLPs on GPU; they also run on CPU, more slowly.

Use the pinned versions, scikit-learn in particular. The split and the K-means communities depend on it: with scikit-learn older than 1.7 the split is different and the numbers will not match. GPU training of the MLPs is not bit-for-bit deterministic, so small differences remain even with the same split. XGBoost results also depend on the library version: with a version other than 2.1.3, or a different split (a different folder name, see below), the numbers can differ noticeably.

## Running

```
cd notebooks
jupyter nbconvert --to notebook --execute TUT.ipynb --output TUT_executed.ipynb
```

or open the notebook and run all cells. Set `TARGET_GPU` and `XGB_DEVICE` in the first cell. A full run, sections 20 and 21 included, took between 50 and 85 minutes per dataset on our machine.

Outputs go to `notebooks/results/<dataset>/pipeline/<signature>/`. The signature is a hash of the prepared data and the parameters (saved in `config_run.json`), so runs with different settings do not overwrite each other. `TARGET_GPU` is one of these parameters and was 1 in our runs: leave it at 1 to get the folder names below, even on a machine with one GPU (the notebook then falls back to the default device). If you get the same folder name as in `results/`, your split and configuration are the same as ours:

| Dataset | Folder |
|---|---|
| TUT | `b93c7a270b31df0a` |
| TUJI1 | `050f48d4fb56f74a` |
| UJIIndoorLoc | `42b4c0b531c790be` |
| SODIndoorLoc | `7e4296224e0afc57` |
| DLULIB | `6f76e6eba62dbc78` |

The notebooks are distributed without outputs. The copies executed for the paper, with Spanish names and comments from before the code was translated, are kept under the git tag `executed-notebooks` (`notebooks/executed/`).

Main files in each folder:

- `summary/extended_{coordinates,floor}_test.csv`: test metrics of each strategy with the K selected on validation.
- `summary/all_runs.csv`: every model, strategy and K, on validation and test, with training times.
- `summary/router_per_K.csv`: router accuracy for each K.
- `extended/`: extended search of federated and routing variants (`results.jsonl` is the full log).
- `paper/`: bootstrap tests, selection bias, federated router and communication cost.

Section 20 also evaluates the configurations equivalent to the original pipeline (the reference federated family at the K chosen on validation, and the CC model at its K), so they are candidates in the final selection. `scripts/regenerate_extended_summaries.py` rebuilds the `extended/` tables from `results.jsonl` with the same selection rules as the notebooks.

Ties on validation are broken in two ways. Section 20 (`extended/summary_best.csv`) keeps the first configuration evaluated; section 21 (`paper/`) and the analyses in `analyses/` take the first row after `pandas.sort_values` with its default, non-stable sort. Eight dataset/model/task/strategy cells have a tie in the extended search: DLULIB KNN FC floor, DLULIB XGBoost CC floor, TUT KNN CC floor, TUT XGBoost CC floor, UJIIndoorLoc KNN CC and FC coordinates, UJIIndoorLoc KNN FC floor and UJIIndoorLoc MLP FC floor. Both rules give the same test value in seven of them. In DLULIB XGBoost CC floor they do not: `summary_best.csv` has K = 3 with threshold 0.6 (98.74 % test FDR), while section 21 and `analyses/results/sec22/extended_selection.csv` use K = 4 with threshold 0.9 (99.51 %). The paper reports the section 21 choice.

## Paper tables

```
python scripts/collect_results.py --results results --out tables
python scripts/latex_tables.py --tables tables
```

The first script gathers the five datasets into a few CSV files, and the second writes the LaTeX rows of Tables II and III and of supplement Tables S6 (extended search), S7 (routing against the oracle) and S8 (communication). Point `--results` at `notebooks/results` to build them from your own runs.

Some values come from `analyses/results` (change it with `--analyses`):

- the local baselines in Tables II and III (XGBoost with `min_child_weight = 1`);
- the asterisks in Tables II, III and S6, from bootstrap intervals with 10000 resamples. The notebooks use 2000, and a few cells close to the limit change;
- the measured traffic of XGBoost (all cycles) and KNN (clients and candidates that take part in each query) in Table S8. The MLP traffic is analytic. `tables/comm.csv` keeps the estimates of the notebooks in the `*_formula` columns.

The number of reference positions in Table I is in `analyses/results/sec24/positions_table1.csv`.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`). The reference will be updated once it is published.

## License

MIT, see `LICENSE`. The datasets keep their own licenses.
