"""Detector calibration loading/application.

Fixes vs. the original notebook:
* the on-disk layout is ``{instr}_calibration_{obs_num}/`` (see the file
  listing in the original notebook cell 0); the notebook looked for
  ``{instr}_calibration/`` so calibration *never* loaded and the defaults
  (dark=0, flat=1, dead=False) silently made calibration a no-op;
* :func:`apply_calibration` is vectorised instead of a Python loop over
  every frame (135k frames/planet for FGS1).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InstrumentSpec:
    name: str
    rows: int
    cols: int

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)


INSTRUMENTS: dict[str, InstrumentSpec] = {
    "AIRS-CH0": InstrumentSpec("AIRS-CH0", 32, 356),
    "FGS1": InstrumentSpec("FGS1", 32, 32),
}

CALIB_FILES = ("dark.parquet", "flat.parquet", "dead.parquet")


def default_calib_array(file_name: str, spec: InstrumentSpec) -> np.ndarray:
    if file_name == "dead.parquet":
        return np.zeros(spec.shape, dtype=bool)
    if file_name == "dark.parquet":
        return np.zeros(spec.shape, dtype=np.float32)
    if file_name == "flat.parquet":
        return np.ones(spec.shape, dtype=np.float32)
    raise ValueError(f"Unknown calibration file: {file_name}")


def calibration_dir(base_path, planet_id, instr, obs_num=0) -> str:
    """Actual layout is ``{instr}_calibration_{obs_num}``; fall back to the
    un-suffixed name so older/different splits still work."""
    root = os.path.join(str(base_path), str(planet_id))
    for suffix in (f"_{obs_num}", ""):
        cand = os.path.join(root, f"{instr}_calibration{suffix}")
        if os.path.isdir(cand):
            return cand
    return os.path.join(root, f"{instr}_calibration_{obs_num}")


def load_calibration_data(planet_id, instr, base_path, obs_num=0, spec=None):
    """Load dark/flat/dead for one planet+observation, defaults when absent."""
    import pyarrow.parquet as pq  # local: keeps numpy-only users import-light

    spec = spec or INSTRUMENTS[instr]
    calib_path = calibration_dir(base_path, planet_id, instr, obs_num)
    out = {}
    for file_name in CALIB_FILES:
        key = file_name.split(".")[0]
        file_path = os.path.join(calib_path, file_name)
        if not os.path.exists(file_path):
            out[key] = default_calib_array(file_name, spec)
            continue
        try:
            arr = pq.read_table(file_path).to_pandas().to_numpy()
            arr = arr.reshape(spec.shape)
            out[key] = arr.astype(bool) if key == "dead" else arr.astype(np.float32)
        except Exception:  # noqa: BLE001 - corrupt/missing calib must not kill a run; defaults are the safe fallback
            out[key] = default_calib_array(file_name, spec)
    return out


def apply_calibration(signal: np.ndarray, calibration: dict) -> np.ndarray:
    """``signal``: (frames, rows, cols). Vectorised dark/flat/dead correction."""
    out = np.asarray(signal, dtype=np.float32) - calibration["dark"]
    dead = calibration["dead"]
    if dead.any():
        out[:, dead] = 0.0
    out /= calibration["flat"] + 1e-10
    return out


def calibrated_chunks(signal, calibration, chunk=1024):
    """Yield calibrated frames in chunks (bounds memory on FGS1's 135k frames)."""
    for i in range(0, signal.shape[0], chunk):
        yield apply_calibration(signal[i : i + chunk], calibration)
