# Spatial communities and federated learning for Wi-Fi fingerprinting

Code and results for the paper *Federated and Cluster-Aware Wi-Fi Fingerprinting: Spatial Communities for Indoor Localization With Heterogeneous Devices*, submitted to IEEE Sensors Journal.

We compare four ways of training a Wi-Fi fingerprinting model:

| | one global model | one model per spatial community |
|---|---|---|
| **centralised** (pooled data) | CG | CC |
| **federated** (one client per device) | FG | FC |

Communities come from K-means on the training reference positions (K = 2..10). An Extra Trees router assigns each query to a community, and K is chosen on validation. Each strategy is run with KNN, XGBoost and an MLP on five public datasets, for horizontal position and, where the subset has more than one floor, floor detection.

## Contents

```
notebooks/            one notebook per dataset, each self-contained (preparation, training, evaluation)
notebooks/executed/   the same notebooks with their outputs
results/     outputs of the runs reported in the paper
scripts/     collect the results into the paper tables
revision/    additional analyses for the revision (see revision/README.md)
```

Each notebook does everything for its dataset: it reads the original files, selects the subset, makes the train/validation/test split, fits the communities, tunes and trains the models, and writes the tables and figures. Sections 20 and 21 (extended search of federated variants and the analyses in the discussion) can be switched off with `EJECUTAR_AMPLIACIONES = False` and `EJECUTAR_PUBLICACION = False`.

Most variable names and output files are in Spanish (`coordenadas` = coordinates, `planta` = floor, `ampliaciones` = extended search, `publicacion` = analyses for the paper).

## Data

The datasets are not included. Download them from the original sources and put the files in `notebooks/dataset/`. Subfolders are fine, except for TUT, whose files must sit directly in `dataset/`.

| Dataset | Files used | Source |
|---|---|---|
| TUT | `Training_*_21Aug17.csv`, `Test_*_21Aug17.csv` (rss, coordinates, device, date) | Lohan et al. (2017), [doi:10.3390/data2040032](https://doi.org/10.3390/data2040032); data: [doi:10.5281/zenodo.889797](https://doi.org/10.5281/zenodo.889797) |
| TUJI1 | `RSS_training.csv`, `Coordinates_training.csv`, `RSS_testing.csv`, `Coordinates_testing.csv` | Klus et al. (2024), [doi:10.1016/j.dib.2024.110356](https://doi.org/10.1016/j.dib.2024.110356); data: [doi:10.5281/zenodo.7641701](https://doi.org/10.5281/zenodo.7641701) |
| UJIIndoorLoc | `trainingData.csv`, `validationData.csv` | Torres-Sospedra et al. (2014), IPIN 2014; data: [doi:10.24432/C5MS59](https://doi.org/10.24432/C5MS59) |
| SODIndoorLoc | `Training_HCXY_All_30.csv`, `Testing_HCXY_All.csv` | Bi et al. (2022), [doi:10.1186/s43020-022-00086-y](https://doi.org/10.1186/s43020-022-00086-y); data: [github.com/renwudao24/SODIndoorLoc](https://github.com/renwudao24/SODIndoorLoc) |
| DLULIB | `DLULIB.zip`, or `Training_DLULIB_Floor{1,2}_All_20.xlsx` and `Testing_DLULIB_Floor{1,2}.xlsx` | Nguyen-Huu et al. (2026), [doi:10.1016/j.dib.2026.113292](https://doi.org/10.1016/j.dib.2026.113292); data: [zenodo.org/records/19434712](https://zenodo.org/records/19434712) |

Section 21 of each notebook writes `publicacion/verificacion_ficheros.csv` with the size and SHA-256 of every input file, so you can check that you have the same versions we used.

Subsets (see the paper for details):

- TUT: five devices with most fingerprints, five floors.
- TUJI1: all fingerprints, one floor.
- UJIIndoorLoc: building 1, floors 0 and 1, devices 6, 7, 13, 14 and 17, duplicates removed, coordinates projected to UTM 30N.
- SODIndoorLoc: HCXY building, raw acquisitions.
- DLULIB: floors 1 and 2, five phone models.

## Environment

The runs in the paper used Python 3.12.3 on Linux, with scikit-learn 1.10.0, XGBoost 2.1.3, Optuna 5.1.0 and PyTorch 2.7 (CUDA 12.8). The MLPs were trained on an NVIDIA RTX 5090 and XGBoost on CPU.

```
conda env create -f environment.yml
conda activate fl-wifi
```

or `pip install -r requirements.txt` in a Python 3.12 environment. Install the PyTorch build that matches your CUDA version if you want to train the MLPs on GPU; on CPU they also run, only slower.

Use the pinned versions, scikit-learn in particular. The train/validation/test split and the K-means communities depend on it: with scikit-learn older than 1.7 the split is different and the numbers will not match. GPU training of the MLPs is not bit-for-bit deterministic, so expect small differences there even with the same split.

## Running

```
cd notebooks
jupyter nbconvert --to notebook --execute TUT.ipynb --output TUT_executed.ipynb
```

or open the notebook and run all cells. Set `TARGET_GPU` and `XGB_DEVICE` in the first cell. A full run, sections 20 and 21 included, took between 50 and 85 minutes per dataset on our machine.

Outputs go to `notebooks/results/<dataset>/pipeline_integrado/<signature>/`. The signature is a hash of the prepared data and the parameters, so runs with different settings never overwrite each other. If you get the same folder name as in `results/`, your split and configuration are identical to ours:

| Dataset | Folder |
|---|---|
| TUT | `bc2d9957bd94ece0` |
| TUJI1 | `16da9aa3d51e1b55` |
| UJIIndoorLoc | `94ea33a875506b17` |
| SODIndoorLoc | `3a6e2916e17a0690` |
| DLULIB | `7ef1edf3902a038d` |

With `REUTILIZAR_RESULTADOS = True` (the default), a notebook reuses whatever it finds in its results folder. Copying `results/` to `notebooks/results/` therefore lets you rerun a notebook and get all tables and figures in a few minutes without training anything. The notebooks in `notebooks/executed/` were produced this way from the final run, which is why the training times printed in them are close to zero; the real times are in `summary/todas_las_ejecuciones.csv`.

The main files in each folder are:

- `summary/extendida_{coordenadas,planta}_test.csv`: test metrics of each strategy with the K selected on validation.
- `summary/todas_las_ejecuciones.csv`: every model, strategy and K, on validation and test.
- `summary/router_por_K.csv`: router accuracy for each K.
- `ampliaciones/`: extended search of federated and routing variants.
- `publicacion/`: bootstrap tests, selection bias, federated router and communication cost.

The configurations equivalent to the original pipeline (the reference federated family at the K chosen on validation, and the CC model at its K) are evaluated at the end of section 20, so they are candidates in the final selection from the first run. In the first release they were only added in section 21, and a second run that reused `resultados.jsonl` selected a different configuration in one case (UJIIndoorLoc, XGBoost FC, coordinates: cyclic XGBoost with 12 cycles, test RMSE 9.27 m, instead of bagging, 9.16 m). The paper, the executed notebooks and the files in `results/` come from the second run. `scripts/regenerate_extended_summaries.py` rebuilds the `ampliaciones/` tables from the complete log with the same rules as the notebooks.

## Paper tables

```
python scripts/collect_results.py --results results --out tables
python scripts/latex_tables.py --tables tables
```

The first script gathers the five datasets into a few CSV files, and the second writes the LaTeX rows of Tables II to VI. Point `--results` at `notebooks/results` to build them from your own runs.

Part of the tables comes from the additional analyses, which the first script reads from `revision/results` (change it with `--revision`):

- the local baselines in Tables II and III (XGBoost with `min_child_weight = 1`);
- the asterisks in Tables II, III and VI, from bootstrap intervals with 10000 resamples. The notebooks use 2000, and a few cells close to the limit change;
- the measured traffic of XGBoost (all cycles) and KNN (clients and candidates that take part in each query) in Table V. The MLP traffic is analytic. `tables/comm.csv` keeps the estimates of the notebooks in the `*_formula` columns.

The number of reference positions in Table I is in `revision/results/revision3/posiciones_tabla1.csv`.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`). The reference will be updated once it is published.

## License

MIT, see `LICENSE`. The datasets keep their own licenses.
