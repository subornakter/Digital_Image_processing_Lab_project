"""Shared image normalization and descriptive statistics for DIP features."""

from typing import Dict

import cv2
import numpy as np


def to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    """Normalize grayscale/RGB/RGBA image data to contiguous uint8 RGB."""
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 4:
        array = array[:, :, :3]
    elif array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Expected grayscale, RGB, or RGBA image; got {array.shape}.")
    if array.size == 0:
        raise ValueError("Image must not be empty.")
    if np.issubdtype(array.dtype, np.floating):
        finite = np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)
        if finite.size and finite.max() <= 1.0 and finite.min() >= 0.0:
            finite = finite * 255.0
        array = finite
    return np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))


def to_gray_float(image: np.ndarray) -> np.ndarray:
    """Convert supported RGB/grayscale input to float32 grayscale in [0, 1]."""
    rgb = to_uint8_rgb(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def scalar_statistics(values: np.ndarray, prefix: str = "") -> Dict[str, float]:
    """Compute stable mean, spread, moments, energy, and histogram entropy."""
    data = np.asarray(values, dtype=np.float64).ravel()
    if data.size == 0:
        data = np.zeros(1, dtype=np.float64)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    mean = float(np.mean(data))
    centered = data - mean
    variance = float(np.mean(centered * centered))
    std = float(np.sqrt(max(variance, 0.0)))
    if std > 1e-12:
        skew = float(np.mean(centered ** 3) / (std ** 3))
        kurtosis = float(np.mean(centered ** 4) / (std ** 4) - 3.0)
    else:
        skew = 0.0
        kurtosis = 0.0
    histogram, _ = np.histogram(data, bins=32)
    probabilities = histogram.astype(np.float64)
    probabilities /= max(float(probabilities.sum()), 1.0)
    nonzero = probabilities[probabilities > 0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)))
    return {
        f"{prefix}mean": mean,
        f"{prefix}std": std,
        f"{prefix}skewness": skew,
        f"{prefix}kurtosis": kurtosis,
        f"{prefix}energy": float(np.mean(data * data)),
        f"{prefix}entropy": entropy,
    }
