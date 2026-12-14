# Ariel Data Challenge 2025 baseline (`2dTo3D` repo)

> **Name note:** this repo is called `2dTo3D`, but its content is a
> [Kaggle](https://www.kaggle.com/competitions/ariel-data-challenge-2025)
> entry for the Ariel Data Challenge 2025 — predicting exoplanet transmission
> spectra from Ariel telescope observations. The name is a leftover from
> when the repo was created; renaming the GitHub repo does not affect the
> code. (An earlier auto-generated README here described a non-existent
> image-to-mesh Python library with PyPI badges — that was wrong and has
> been replaced by this file.)

## What it does

For each planet it loads the AIRS-CH0 / FGS1 detector signals, applies
dark/flat/dead-pixel calibration, summarises each observation with
per-instrument PCA projections (mean/std over frames), joins stellar
parameters, and trains a model that predicts the 283-point spectrum
(`mu_*`) with uncertainties (`sigma_*`). Output is validated against
`sample_submission.csv` before anything is written.

## Layout

```
src/ariel_challenge/
  calibration.py   dark/flat/dead loading (obs-suffixed dirs) + vectorised apply
  data.py          signal loading, PlanetFeatureExtractor (PCA fitted once on train)
  dataset.py       train-only StandardScaler, spectrum target handling
  model.py         residual-MLP SpectrumModel + clamped Gaussian NLL
  train.py         training loop, validation split, early stopping, predict
  submission.py    build + validate submission (shape/order/finite/sigma>0)
  cli.py           `prepare` / `run-all` commands
ariel-data-challenge-1.ipynb   thin Kaggle/local driver notebook (no outputs)
tests/test_ariel.py            synthetic-data tests covering each bug below
```

## Bugs fixed vs. the original Kaggle notebook (v5)

| # | v5 behaviour | Consequence | Fix |
|---|---|---|---|
| 1 | Trained on `head(30)`, predicted `head(10)`; saved submission shape `(1, 567)` | Invalid/incomplete competition submission | All planets by default; submission asserted against `sample_submission` |
| 2 | Calibration path `{instr}_calibration/` — data is in `{instr}_calibration_0/` | Calibration silently fell back to dark=0/flat=1/dead=False (a no-op) | Obs-suffixed dir, with regression test |
| 3 | `PCA().fit_transform()` separately per planet | Component *k* means something different in every row | One PCA per instrument fitted on pooled train frames |
| 4 | Test `StandardScaler` fit on test features | Leakage + train/test scaled inconsistently | Scaler fit on train only, reused for test |
| 5 | TransformerEncoder over a single token; unclamped logvar; fixed 5 epochs, last epoch saved as "best" | Attention over 1 position is a no-op; sigma can collapse; no model selection | Residual MLP, clamped logvar, val split + early stopping |
| 6 | Python loop over 135k frames/planet in float64 | Slow, ~1 GB per FGS1 observation | Vectorised, chunked, float32 |

## Run it

```bash
pip install -r requirements.txt        # or: pip install -e .
# DATA_DIR contains train.csv, *_star_info.csv, sample_submission.csv,
# adc_info.csv and the train/ + test/ signal folders (Kaggle layout)
python -m ariel_challenge.cli prepare --data-dir DATA --out-dir features/
python -m ariel_challenge.cli run-all --data-dir DATA --out submission.csv --epochs 30
```

Smoke test (tiny subsets, not a real submission):
```bash
python -m ariel_challenge.cli run-all --data-dir DATA --max-train 20 --max-test 5 --epochs 1
```
`run-all` prints a warning and the output is partial when `--max-*` is used.

**On Kaggle:** open `ariel-data-challenge-1.ipynb`, upload `src/` as a
notebook dataset (the import cell searches `/kaggle/input/*/src`), attach
the Ariel competition data, and Run All. Env vars `ARIEL_MAX_TRAIN`,
`ARIEL_MAX_TEST`, `ARIEL_EPOCHS` control size/epochs.

## Tests

```bash
pip install -e .[dev] && python -m pytest -q    # synthetic data, no Kaggle download needed
ruff check src tests
```

## Limitations (honest baseline)

Per-planet mean/std of PCA projections discards transit time structure;
treat this as a correct, runnable baseline to improve on (e.g. sequence
models over binned light curves), not a leaderboard-tuned entry. No score
is claimed: validation NLL from the training run is the selection metric.

License: MIT (see LICENSE). Competition data is not included in this repo.
