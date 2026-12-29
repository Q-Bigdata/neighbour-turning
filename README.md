# Neighbour turning in jackdaw flocks

Analysis for *Neighbour turning forecasts jackdaw flight turns and bounds trajectory-based rule inference*.

## Environment

Use Python 3.13 in an isolated environment and install the pinned dependencies.

```sh
python -m pip install -r requirements.txt
```

## Rebuild the figures and tables

From this directory, run:

```sh
python -B replay_results.py replay
```

The command needs an empty output directory. It redraws Figs. 1–4 and Supplementary
Figs. 1 and 3 from the archived per-fold scores and calibration results in `results/`
(including the pedestrian $W = 0.4\text{ s}$ boosted-tree runs, the jackdaw dense-history
and causal local-background joint controls in `results/jackdaw_dense_joint_results.csv`,
and the diagnostic control tables in `results/diag_*.csv`).
The replay writes six PNGs in `replay/figures/`, LaTeX tables (`table1.tex` and
`si_tab_*.tex`, including Supplementary Tables 17–20) in `replay/tables/tex/` and
`replay/Source_Data.xlsx` (17 sheets). The workbook includes
the archived time series for Supplementary Fig. 2. The underlying trajectory
snapshots are not part of the score archive. To include a local copy of the
submitted image, pass `--suppfig2 path/to/SuppFig2.png` to the replay command.
The full simulation below draws this figure from new trajectories.
The track counts and rounded durations used to replay Table 1 come from the submitted
table.

## Run from the trajectory deposits

Place the exact files listed in `input_checksums.sha256` in the following layout under
`data/`. The three Dryad data records carry CC0. For the pedestrian data, use the
conditions provided by the archive.

| Path under `data/` | Deposit |
|---|---|
| `jackdaw/DataS1.txt` | [Zenodo 5007024](https://zenodo.org/records/5007024) |
| `tetra/4.zip`, `5.zip`, `8.zip`, `10.zip`, `metadata.txt` in `tetra/` | [Zenodo 5021771](https://zenodo.org/records/5021771) |
| `locust/data_recording.mat`, `locust/data_recording2.mat` | [Zenodo 10463065](https://zenodo.org/records/10463065), members of `Data.zip` |
| `human/traj_UNI_CORR_500_01.txt` through `09.txt` | [Jülich archive](https://ped.fz-juelich.de/da/doku.php?id=corridor5), corrected 25 Hz files |

```sh
python -B run_all.py data work
```

The entry point validates the input hashes and requires an empty output directory.
It standardizes the tracks, builds features, fits the held-out models and calibration,
and writes figures, tables, a fold map and Source Data. The full run can take several hours
and requires substantially more memory than replaying the archived results. Use generated
intermediates from the current run. This mode draws Supplementary Fig. 2 from the newly
simulated trajectories.

The jackdaw main fit can be run separately with the verified `DataS1.txt`:

```sh
python -B standardise.py data work/tracks jackdaw
python -B build2.py work/tracks work/rows jackdaw main
python -B analyse2.py work/rows work/tables jackdaw main main
```

At 0.4 s, the archived main analysis has 47,097 scored rows across five held-out
recording blocks. The mean paired gain in held-out R² for `SVO - SV` is approximately
0.07532. SV includes focal motion, neighbour configuration and velocity-weighted
terms. SVO adds the three nearest neighbours' turning rates. The fold labels are in
`results/fold_map.csv`.

The jackdaw dense frame-by-frame history, causal local-background joint controls and
leave-out-Flock-04 refits (Supplementary Table 17) are reproduced from standardized
jackdaw tracks by `run_jackdaw_joint.py` together with `run_diagnostics.py` (producing the 54-row `results/jackdaw_dense_joint_results.csv`).
The symmetric simulated dense-history calibration (Supplementary Table 18), jackdaw
six-label diagnostics and dense-history absolute $R^2$ summaries (Supplementary Table 19),
and dimensionally consistent equation (1) pedestrian scaling check (Supplementary Table 20)
are reproduced by `run_diagnostics.py`.

## License

The software is available under the [MIT License](LICENSE). The original trajectory data are available separately under the terms of their respective archives.
