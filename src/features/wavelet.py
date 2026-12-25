"""Adaptive multi-level 2D wavelet-subband statistics.

The discrete wavelet transform recursively splits an image into approximation
and horizontal, vertical, and diagonal detail subbands. Subband energy,
dispersion, and entropy describe edges and texture at multiple scales. The
decomposition depth is bounded by the image dimensions, which keeps 32x32
images valid while preserving a fixed feature schema.
"""

from typing import Dict, Tuple

import numpy as np
import pywt

from src.features._utils import scalar_statistics, to_gray_float


MAX_LEVELS = 3
_BANDS = ("approximation", "horizontal", "vertical", "diagonal")
_STAT_NAMES = ("mean", "std", "skewness", "kurtosis", "energy", "entropy")


def _store_stats(
    features: Dict[str, float],
    wavelet_name: str,
    level: int,
    band_name: str,
    band: np.ndarray,
) -> None:
    """Add the same statistics for any wavelet subband."""
    values = scalar_statistics(band)
    for statistic in _STAT_NAMES:
        features[f"{wavelet_name}_level_{level}_{band_name}_{statistic}"] = values[
            statistic
        ]


def extract_wavelet_features(image: np.ndarray) -> Dict[str, float]:
    """Extract Haar and db2 approximation/detail statistics at up to 3 levels."""
    gray = to_gray_float(image)
    features: Dict[str, float] = {}
    for wavelet_name in ("haar", "db2"):
        approximation = gray
        maximum_level = min(
            MAX_LEVELS,
            pywt.dwt_max_level(
                min(gray.shape),
                pywt.Wavelet(wavelet_name).dec_len,
            ),
        )
        for level in range(1, MAX_LEVELS + 1):
            if level <= maximum_level:
                approximation, details = pywt.dwt2(approximation, wavelet_name)
                horizontal, vertical, diagonal = details
                bands: Tuple[np.ndarray, ...] = (
                    approximation,
                    horizontal,
                    vertical,
                    diagonal,
                )
                for band_name, band in zip(_BANDS, bands):
                    _store_stats(features, wavelet_name, level, band_name, band)
            else:
                for band_name in _BANDS:
                    for statistic in _STAT_NAMES:
                        features[
                            f"{wavelet_name}_level_{level}_{band_name}_{statistic}"
                        ] = 0.0
    # Synthesis can produce scale-dependent detail unlike camera optics.
    return features
