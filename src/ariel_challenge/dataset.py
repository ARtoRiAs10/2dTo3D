"""Torch dataset with a scaler fitted on TRAIN ONLY.

The original notebook constructed the test dataset the same way as the
train dataset, i.e. ``StandardScaler().fit(test_features)`` -- test
statistics leaked into preprocessing and train/test were scaled
differently. Here: ``fit_scaler`` on train, ``ArielDataset.from_train``
for train, ``.transform`` reuses that scaler for validation/test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def spectrum_columns(df: pd.DataFrame, n: int = 283) -> list[str]:
    cols = [f"mu_{i}" for i in range(n)]
    if all(c in df.columns for c in cols):
        return cols
    # positional fallback (original notebook behaviour), but checked
    pos = list(df.columns[1 : 1 + n])
    if len(pos) != n:
        raise ValueError(f"expected {n} spectrum columns, got {len(pos)}")
    return pos


def fit_scaler(df: pd.DataFrame, feature_cols) -> StandardScaler:
    return StandardScaler().fit(df[feature_cols].fillna(0.0).values.astype(np.float32))


class ArielDataset:
    """Numpy-backed dataset; ``to_torch()`` yields (x, y|None) tensors."""

    def __init__(self, df, feature_cols, scaler: StandardScaler,
                 targets: np.ndarray | None = None):
        self.planet_ids = df["planet_id"].values
        self.features = scaler.transform(
            df[feature_cols].fillna(0.0).values.astype(np.float32))
        self.targets = targets

    @classmethod
    def from_train(cls, df, feature_cols, targets_df=None):
        scaler = fit_scaler(df, feature_cols)
        targets = None
        if targets_df is not None:
            cols = spectrum_columns(targets_df)
            by_id = targets_df.set_index("planet_id")
            targets = by_id.loc[df["planet_id"], cols].values.astype(np.float32)
        return cls(df, feature_cols, scaler, targets), scaler

    @classmethod
    def for_inference(cls, df, feature_cols, scaler):
        return cls(df, feature_cols, scaler, None)

    def __len__(self):
        return len(self.planet_ids)

    def numpy(self):
        return self.features, self.targets

    def to_torch(self):
        import torch

        x = torch.tensor(self.features, dtype=torch.float32)
        if self.targets is None:
            return x
        return x, torch.tensor(self.targets, dtype=torch.float32)
