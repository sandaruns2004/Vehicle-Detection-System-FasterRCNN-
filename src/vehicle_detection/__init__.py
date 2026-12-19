"""Reusable vehicle detection inference package."""

from .config import CLASS_NAMES, VEHICLE_CLASS_IDS, discover_checkpoints, discover_sample_images
from .model import load_detector, resolve_device
from .predict import Detection, PredictionResult, annotate_image, predict_image

__all__ = [
    "CLASS_NAMES",
    "VEHICLE_CLASS_IDS",
    "Detection",
    "PredictionResult",
    "annotate_image",
    "discover_checkpoints",
    "discover_sample_images",
    "load_detector",
    "predict_image",
    "resolve_device",
]
