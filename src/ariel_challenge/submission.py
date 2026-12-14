"""Submission building/validation -- the notebook's output had shape
(1, 567): one planet. A valid Ariel submission has exactly one row per
``sample_submission`` planet_id, in the same order, with 283 mu_* and
283 sigma_* columns, finite values and sigma > 0. Fail loudly otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_submission(planet_ids, mu, sigma, sigma_floor=1e-4, n_wavelengths=283):
    mu = np.asarray(mu, dtype=np.float64)
    sigma = np.clip(np.asarray(sigma, dtype=np.float64), sigma_floor, None)
    if mu.shape != sigma.shape or mu.ndim != 2 or mu.shape[1] != n_wavelengths:
        raise ValueError(f"mu/sigma shape mismatch: {mu.shape} vs {sigma.shape}")
    if len(planet_ids) != mu.shape[0]:
        raise ValueError(f"{len(planet_ids)} planet_ids for {mu.shape[0]} prediction rows")
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all()):
        raise ValueError("non-finite values in predictions")
    cols = [f"mu_{i}" for i in range(n_wavelengths)] + \
        [f"sigma_{i}" for i in range(n_wavelengths)]
    out = pd.DataFrame(np.hstack([mu, sigma]), columns=cols)
    out.insert(0, "planet_id", list(planet_ids))
    return out


def validate_submission(df: pd.DataFrame, sample_submission: pd.DataFrame) -> None:
    expected_cols = list(sample_submission.columns)
    if list(df.columns) != expected_cols:
        raise ValueError(
            f"column mismatch:\n got {list(df.columns)[:5]}...({len(df.columns)})\n"
            f" want {expected_cols[:5]}...({len(expected_cols)})")
    if df["planet_id"].tolist() != sample_submission["planet_id"].tolist():
        raise ValueError(
            f"planet_id/order mismatch: {len(df)} rows vs sample {len(sample_submission)} "
            f"(first got {df['planet_id'].head(3).tolist()}, want "
            f"{sample_submission['planet_id'].head(3).tolist()})")
    vals = df.drop(columns="planet_id").values
    if not np.isfinite(vals).all():
        raise ValueError("non-finite values in submission")
    sig = df[[c for c in df.columns if c.startswith("sigma_")]].values
    if not (sig > 0).all():
        raise ValueError("sigma must be > 0")
