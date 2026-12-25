"""Local binary pattern and gray-level co-occurrence texture features.

Uniform LBP encodes local intensity comparisons into a compact rotation-aware
histogram. A gray-level co-occurrence matrix (GLCM) counts intensity pairs at
specified distances and angles, from which contrast, homogeneity, energy,
correlation, dissimilarity, and ASM are derived. Generated textures may have
different local repetition and co-occurrence patterns from natural images.
"""

from typing import Dict, Tuple

import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.features._utils import to_gray_float


LBP_POINTS = 8
LBP_RADIUS = 1
LBP_BINS = LBP_POINTS + 2
GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES = (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
GLCM_PROPERTIES = (
    "contrast",
    "homogeneity",
    "energy",
    "correlation",
    "dissimilarity",
    "ASM",
)


def lbp_map(image: np.ndarray) -> np.ndarray:
    """Return the P=8, R=1 uniform LBP code map as float32."""
    gray = to_gray_float(image)
    return local_binary_pattern(
        np.round(gray * 255.0).astype(np.uint8),
        P=LBP_POINTS,
        R=LBP_RADIUS,
        method="uniform",
    ).astype(np.float32)


def extract_texture_features(image: np.ndarray) -> Dict[str, float]:
    """Extract normalized uniform-LBP histogram and multi-offset GLCM properties."""
    gray = to_gray_float(image)
    codes = lbp_map(image)
    histogram, _ = np.histogram(
        codes,
        bins=np.arange(-0.5, LBP_BINS + 0.5, 1.0),
        density=False,
    )
    histogram = histogram.astype(np.float64)
    histogram /= max(float(histogram.sum()), 1.0)
    quantized = np.minimum((gray * 16).astype(np.uint8), 15)
    min_dimension = min(gray.shape)
    distances = tuple(
        min(distance, max(min_dimension - 1, 1)) for distance in GLCM_DISTANCES
    )
    cooccurrence = graycomatrix(
        quantized,
        distances=distances,
        angles=GLCM_ANGLES,
        levels=16,
        symmetric=True,
        normed=True,
    )

    features: Dict[str, float] = {
        f"lbp_uniform_hist_{index}": float(value)
        for index, value in enumerate(histogram)
    }
    for property_name in GLCM_PROPERTIES:
        property_values = np.nan_to_num(
            graycoprops(cooccurrence, property_name),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        for distance_index, requested_distance in enumerate(GLCM_DISTANCES):
            for angle_index, angle in enumerate(GLCM_ANGLES):
                features[
                    f"glcm_{property_name}_d{requested_distance}_a{angle_index}"
                ] = float(property_values[distance_index, angle_index])
    # AI-generated patterns can have overly regular local textures and gray-level pairs.
    return features
