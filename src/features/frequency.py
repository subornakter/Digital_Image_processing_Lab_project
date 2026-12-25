"""Frequency-domain and block-transform features for image forensics.

The 2D discrete Fourier transform represents an image as spatial frequencies;
fftshift centers the DC component, and radial averages summarize directional
frequency energy. Block DCT coefficients provide a complementary local
frequency view. Generated images can contain spectral peaks, excess smoothness,
or periodic upsampling/checkerboard structure not typical of camera pipelines.
"""

from typing import Dict, List

import cv2
import numpy as np

from src.features._utils import to_gray_float


RADIAL_BINS = 8
_MAX_RADIUS = float(np.sqrt(0.5 ** 2 + 0.5 ** 2))
_DCT_HIGH_MASK = np.add.outer(np.arange(8), np.arange(8)) >= 8


def radial_power_spectrum(gray: np.ndarray, bins: int = RADIAL_BINS) -> np.ndarray:
    """Return normalized mean log power in fixed radial-frequency bins."""
    if bins < 1:
        raise ValueError("bins must be positive.")
    image = np.asarray(gray, dtype=np.float64)
    spectrum = np.fft.fftshift(np.fft.fft2(image))
    power = np.abs(spectrum) ** 2
    total = float(power.sum())
    if total > 0:
        power /= total
    height, width = image.shape
    fy = np.fft.fftshift(np.fft.fftfreq(height))
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    bin_edges = np.linspace(0.0, _MAX_RADIUS + 1e-12, bins + 1)
    indices = np.clip(np.digitize(radius.ravel(), bin_edges) - 1, 0, bins - 1)
    log_power = np.log1p(power.ravel() * image.size)
    sums = np.bincount(indices, weights=log_power, minlength=bins)
    counts = np.bincount(indices, minlength=bins)
    return sums / np.maximum(counts, 1)


def extract_frequency_features(image: np.ndarray) -> Dict[str, float]:
    """Extract FFT radial energy, spectral-peak, and block-DCT statistics."""
    gray = to_gray_float(image)
    height, width = gray.shape
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    log_magnitude = np.log1p(np.abs(spectrum))
    power = np.abs(spectrum) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(height))
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    non_dc = radius > 0
    total_power = float(power[non_dc].sum())
    high_mask = radius >= 0.35
    high_ratio = (
        float(power[high_mask].sum() / total_power) if total_power > 1e-15 else 0.0
    )
    radial = radial_power_spectrum(gray)

    peak_count = 0
    if height >= 3 and width >= 3 and total_power > 1e-15:
        peak_map = cv2.dilate(power.astype(np.float32), np.ones((3, 3), np.uint8))
        values = power[non_dc]
        threshold = float(np.mean(values) + 3.0 * np.std(values))
        peak_count = int(
            np.count_nonzero((power >= peak_map) & non_dc & (power > threshold))
        )

    dct_ac: List[float] = []
    dct_high: List[float] = []
    dct_dc: List[float] = []
    block_size = 8
    for top in range(0, height - block_size + 1, block_size):
        for left in range(0, width - block_size + 1, block_size):
            block = gray[top : top + block_size, left : left + block_size]
            coefficients = cv2.dct(block.astype(np.float32))
            ac = coefficients.copy()
            ac[0, 0] = 0.0
            dct_ac.extend(np.abs(ac).ravel())
            dct_high.extend((ac[_DCT_HIGH_MASK] ** 2).ravel())
            dct_dc.append(float(coefficients[0, 0]))

    dct_ac_array = np.asarray(dct_ac, dtype=np.float64)
    dct_high_array = np.asarray(dct_high, dtype=np.float64)
    dct_energy = float(np.sum(dct_ac_array ** 2))
    high_dct_ratio = (
        float(np.sum(dct_high_array) / dct_energy) if dct_energy > 1e-15 else 0.0
    )

    features: Dict[str, float] = {
        "fft_log_magnitude_mean": float(np.mean(log_magnitude)),
        "fft_log_magnitude_std": float(np.std(log_magnitude)),
        "fft_log_magnitude_max": float(np.max(log_magnitude)),
        "fft_high_frequency_energy_ratio": high_ratio,
        "fft_spectral_peak_density": float(peak_count / max(height * width, 1)),
        "fft_spectral_peak_max": (
            float(np.max(power[non_dc])) if total_power > 1e-15 else 0.0
        ),
        "dct_high_frequency_energy_ratio": high_dct_ratio,
        "dct_ac_mean": float(np.mean(dct_ac_array)) if dct_ac_array.size else 0.0,
        "dct_ac_std": float(np.std(dct_ac_array)) if dct_ac_array.size else 0.0,
        "dct_dc_mean": float(np.mean(dct_dc)) if dct_dc else 0.0,
        "dct_dc_std": float(np.std(dct_dc)) if dct_dc else 0.0,
    }
    for index, value in enumerate(radial):
        features[f"fft_radial_log_power_{index}"] = float(value)
    # AI image upsampling and generator artifacts can leave periodic frequency peaks.
    return features
