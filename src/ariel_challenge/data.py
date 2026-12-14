"""Signal loading + per-planet features.

Fixes vs. the original notebook:
* PCA is fitted **once per instrument on frames pooled across training
  planets** and reused for every planet. The notebook called
  ``PCA().fit_transform()`` per planet, so component *k* meant something
  different for every row -- the model could not learn from those columns.
* Features are computed chunkwise in float32 (no per-frame Python loop,
  no float64 copy of a 135k-frame FGS1 observation).
* ADC gain/offset is passed in explicitly instead of read from a global.
* No ``head(30)`` / ``head(10)`` truncation: limits are explicit CLI args
  (default: all planets), mainly for smoke tests.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .calibration import INSTRUMENTS, apply_calibration, load_calibration_data

STELLAR_FEATURES = ["Rs", "Ms", "Ts", "Mp", "e", "P", "sma", "i"]
N_WAVELENGTHS = 283


def _adc(adc_info: pd.DataFrame, instr: str) -> tuple[float, float]:
    return (
        float(adc_info.loc[0, f"{instr}_adc_gain"]),
        float(adc_info.loc[0, f"{instr}_adc_offset"]),
    )


def load_signal_file(planet_id, instr, base_path, obs_num=0, adc_info=None):
    """Return (frames, rows, cols) float32 after ADC correction."""
    import pyarrow.parquet as pq

    spec = INSTRUMENTS[instr]
    path = os.path.join(str(base_path), str(planet_id), f"{instr}_signal_{obs_num}.parquet")
    data = pq.read_table(path).to_pandas().to_numpy(dtype=np.uint16)
    data = data.reshape(-1, *spec.shape).astype(np.float32)
    if adc_info is not None:
        gain, offset = _adc(adc_info, instr)
        data = data / gain + offset
    return data


def _sample_frames(frames: np.ndarray, max_frames: int, rng: np.random.Generator):
    if frames.shape[0] > max_frames:
        idx = rng.choice(frames.shape[0], size=max_frames, replace=False)
        return frames[np.sort(idx)]
    return frames


class PlanetFeatureExtractor:
    """One PCA per instrument, fitted on pooled training frames."""

    def __init__(self, instr_list=("AIRS-CH0", "FGS1"), n_components=8,
                 max_fit_frames_per_planet=512, seed=42):
        self.instr_list = list(instr_list)
        self.n_components = n_components
        self.max_fit_frames_per_planet = max_fit_frames_per_planet
        self.seed = seed
        self.pcas: dict[str, PCA] = {}
        self.feature_cols: list[str] = []

    # -- internals -----------------------------------------------------
    def _calibrated_sample(self, planet_id, instr, base_path, adc_info, rng):
        sig = load_signal_file(planet_id, instr, base_path, adc_info=adc_info)
        cal = load_calibration_data(planet_id, instr, base_path)
        flat = apply_calibration(sig, cal).reshape(sig.shape[0], -1)
        return _sample_frames(flat, self.max_fit_frames_per_planet, rng)

    def fit(self, planet_ids, base_path, adc_info):
        rng = np.random.default_rng(self.seed)
        for instr in self.instr_list:
            pooled = np.vstack([
                self._calibrated_sample(pid, instr, base_path, adc_info, rng)
                for pid in planet_ids
            ])
            k = min(self.n_components, pooled.shape[1], pooled.shape[0])
            self.pcas[instr] = PCA(n_components=k, random_state=self.seed).fit(pooled)
        self.feature_cols = [
            f"{instr}_{stat}_pca_{i}"
            for instr in self.instr_list
            for stat in ("mean", "std")
            for i in range(self.n_components)
        ]
        return self

    def transform_one(self, planet_id, base_path, adc_info) -> np.ndarray:
        feats: list[float] = []
        for instr in self.instr_list:
            pca = self.pcas[instr]
            sig = load_signal_file(planet_id, instr, base_path, adc_info=adc_info)
            cal = load_calibration_data(planet_id, instr, base_path)
            # chunked projection -> per-component mean/std over all frames
            sums = np.zeros(pca.n_components_)
            sqsums = np.zeros(pca.n_components_)
            n = 0
            for i in range(0, sig.shape[0], 1024):
                frames = apply_calibration(sig[i:i + 1024], cal).reshape(-1, sig.shape[1] * sig.shape[2])
                proj = pca.transform(frames)
                sums += proj.sum(axis=0)
                sqsums += (proj ** 2).sum(axis=0)
                n += proj.shape[0]
            mean = sums / max(n, 1)
            var = np.maximum(sqsums / max(n, 1) - mean ** 2, 0.0)
            vals = np.concatenate([mean, np.sqrt(var)])
            if len(vals) < 2 * self.n_components:  # PCA capped by pooled size
                vals = np.pad(vals, (0, 2 * self.n_components - len(vals)))
            feats.extend(vals.tolist())
        return np.asarray(feats, dtype=np.float64)

    def transform(self, planet_ids, base_path, adc_info) -> pd.DataFrame:
        rows = [self.transform_one(pid, base_path, adc_info) for pid in planet_ids]
        df = pd.DataFrame(rows, columns=self.feature_cols)
        df.insert(0, "planet_id", list(planet_ids))
        return df


def prepare_dataset(meta_df, star_info, feature_df, feature_cols=None):
    """Join star info + precomputed planet features. Pure pandas, no I/O.

    Splitting feature extraction out lets you cache it to parquet and
    re-run modelling in seconds instead of re-reading raw signals.
    """
    out = meta_df.merge(star_info, on="planet_id", how="left")
    out = out.merge(feature_df, on="planet_id", how="left", suffixes=("", "_feat"))
    if feature_cols is None:
        feature_cols = [c for c in feature_df.columns if c != "planet_id"]
    missing = [c for c in STELLAR_FEATURES + list(feature_cols) if c not in out.columns]
    if missing:
        raise ValueError(f"prepare_dataset: missing columns {missing}")
    return out, list(feature_cols)


def extract_features(planet_ids, base_path, adc_info, fit_ids=None,
                       instr_list=("AIRS-CH0", "FGS1"), n_components=8, **kw):
    """Fit PCA on ``fit_ids`` (defaults to ``planet_ids``), transform all."""
    ex = PlanetFeatureExtractor(instr_list, n_components, **kw)
    ex.fit(list(fit_ids or planet_ids), base_path, adc_info)
    return ex.transform(planet_ids, base_path, adc_info), ex.feature_cols
