"""Gradient, edge-density, and Laplacian descriptors.

Sobel derivatives estimate image gradients, the Laplacian responds to rapid
intensity changes, and Canny identifies connected strong edges. A gradient
orientation histogram summarizes dominant edge directions. Generated imagery
may differ from photographs in edge sharpness, orientation regularity, or
small-scale detail introduced by rendering and upsampling.
"""

from typing import Dict

import cv2
import numpy as np

from src.features._utils import scalar_statistics, to_gray_float


ORIENTATION_BINS = 9


def canny_edge_map(image: np.ndarray) -> np.ndarray:
    """Return a median-adaptive Canny binary edge map."""
    gray = np.round(to_gray_float(image) * 255.0).astype(np.uint8)
    median = float(np.median(gray))
    lower = int(max(0.0, 0.66 * median))
    upper = int(min(255.0, max(lower + 1, 1.33 * median)))
    if min(gray.shape) < 3:
        return np.zeros_like(gray)
    return cv2.Canny(gray, lower, upper)


def extract_edge_features(image: np.ndarray) -> Dict[str, float]:
    """Summarize Sobel magnitude, Laplacian response, Canny density, and direction."""
    gray = to_gray_float(image)
    gray_u8 = np.round(gray * 255.0).astype(np.uint8)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.sqrt(sobel_x * sobel_x + sobel_y * sobel_y)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    edges = canny_edge_map(image) > 0

    angle = np.arctan2(sobel_y, sobel_x) % np.pi
    histogram, _ = np.histogram(
        angle,
        bins=ORIENTATION_BINS,
        range=(0.0, np.pi),
        weights=magnitude,
    )
    histogram = histogram.astype(np.float64)
    histogram /= max(float(histogram.sum()), 1.0)

    features: Dict[str, float] = {
        "canny_edge_density": float(np.mean(edges)),
        "edge_orientation_entropy": float(
            -np.sum(histogram[histogram > 0] * np.log2(histogram[histogram > 0]))
        ),
    }
    features.update(scalar_statistics(magnitude, prefix="sobel_magnitude_"))
    features.update(scalar_statistics(laplacian, prefix="laplacian_"))
    for index, value in enumerate(histogram):
        features[f"gradient_orientation_hist_{index}"] = float(value)
    # AI renderers can leave different edge density and gradient-direction statistics.
    return features
