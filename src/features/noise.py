"""Spatial denoising residual features for digital image forensics.

A residual is formed by subtracting a denoised image from its source. Gaussian,
median, bilateral, and wavelet denoisers suppress different kinds of structure;
residual moments, entropy, and residual FFT summarize what remains. Synthetic
images may have unusually smooth regions or generator-specific high-frequency
residuals compared with sensor, demosaicing, and compression noise.
"""

from typing import Dict, List, Tuple, Union

import cv2
import numpy as np
import pywt

from src.features._utils import scalar_statistics, to_gray_float


def wavelet_denoise(gray: np.ndarray) -> np.ndarray:
    """Apply soft-threshold denoising with a size-adaptive Haar decomposition."""
    maximum_level = pywt.dwt_max_level(min(gray.shape), pywt.Wavelet("haar").dec_len)
    level = min(2, maximum_level)
    if level < 1:
        return gray.copy()
    coefficients = pywt.wavedec2(gray, "haar", level=level)
    finest_detail = coefficients[-1]
    sigma = float(np.median(np.abs(finest_detail[2])) / 0.6745)
    if not np.isfinite(sigma) or sigma <= 1e-12:
        return gray.copy()
    threshold = sigma * np.sqrt(2.0 * np.log(max(gray.size, 2)))
    filtered: List[
        Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]
    ] = [coefficients[0]]
    for horizontal, vertical, diagonal in coefficients[1:]:
        filtered.append(
            (
                pywt.threshold(horizontal, threshold, mode="soft"),
                pywt.threshold(vertical, threshold, mode="soft"),
                pywt.threshold(diagonal, threshold, mode="soft"),
            )
        )
    reconstructed = pywt.waverec2(filtered, "haar")
    return np.clip(reconstructed[: gray.shape[0], : gray.shape[1]], 0.0, 1.0)


def _residual_spectrum(residual: np.ndarray) -> Dict[str, float]:
    """Measure residual high-frequency energy, centroid, and peak concentration."""
    spectrum = np.fft.fftshift(np.fft.fft2(residual))
    power = np.abs(spectrum) ** 2
    height, width = residual.shape
    fy = np.fft.fftshift(np.fft.fftfreq(height))
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    total = float(power.sum())
    if total <= 1e-15:
        return {
            "high_ratio": 0.0,
            "centroid": 0.0,
            "peak_concentration": 0.0,
        }
    highest = float(power[radius >= 0.35].sum() / total)
    centroid = float(np.sum(radius * power) / total)
    strongest_peaks = np.sort(power.ravel())[-min(5, power.size) :]
    peak_concentration = float(strongest_peaks.sum() / total)
    return {
        "high_ratio": highest,
        "centroid": centroid,
        "peak_concentration": peak_concentration,
    }


def extract_noise_features(image: np.ndarray) -> Dict[str, float]:
    """Compare four denoising residuals using moments and residual FFT measures."""
    gray = to_gray_float(image)
    source = gray.astype(np.float32)
    gray_u8 = np.round(gray * 255.0).astype(np.uint8)
    denoisers = {
        "gaussian": cv2.GaussianBlur(source, (0, 0), sigmaX=1.0),
        "median": cv2.medianBlur(gray_u8, 3).astype(np.float32) / 255.0,
        "bilateral": cv2.bilateralFilter(gray_u8, 5, 25, 3).astype(np.float32) / 255.0,
        "wavelet": wavelet_denoise(gray),
    }
    features: Dict[str, float] = {}
    for name, denoised in denoisers.items():
        residual = source - denoised
        features.update(scalar_statistics(residual, prefix=f"{name}_residual_"))
        for key, value in _residual_spectrum(residual).items():
            features[f"{name}_residual_fft_{key}"] = value
    # Residual patterns vary with capture, generation, denoising and compression pipelines.
    return features
