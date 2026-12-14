"""Ariel Data Challenge 2025 baseline: calibrated per-planet features -> spectrum."""

from .calibration import apply_calibration, load_calibration_data
from .data import INSTRUMENTS, PlanetFeatureExtractor, prepare_dataset
from .submission import build_submission, validate_submission

__all__ = [
    "INSTRUMENTS",
    "PlanetFeatureExtractor",
    "apply_calibration",
    "build_submission",
    "load_calibration_data",
    "prepare_dataset",
    "validate_submission",
]
__version__ = "0.2.0"
