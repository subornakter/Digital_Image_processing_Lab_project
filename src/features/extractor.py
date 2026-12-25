"""Compose the classical DIP feature groups into classifier-ready vectors.

Each feature family has an independent extractor and stable names, allowing
the same image representation to be reused in grouped ablation experiments.
The grouped view makes it possible to measure which classical DIP concepts
generalize across resolutions instead of treating feature extraction as a
black-box operation.
"""

from typing import Callable, Dict, Mapping

import numpy as np

from src.features.color import extract_color_features
from src.features.edge import extract_edge_features
from src.features.frequency import extract_frequency_features
from src.features.noise import extract_noise_features
from src.features.texture import extract_texture_features
from src.features.wavelet import extract_wavelet_features


FeatureMap = Dict[str, float]
FeatureExtractor = Callable[[np.ndarray], FeatureMap]

FEATURE_EXTRACTORS: Mapping[str, FeatureExtractor] = {
    "fft": extract_frequency_features,
    "noise": extract_noise_features,
    "wavelet": extract_wavelet_features,
    "texture": extract_texture_features,
    "edge": extract_edge_features,
    "color": extract_color_features,
}


def extract_feature_groups(image: np.ndarray) -> Dict[str, FeatureMap]:
    """Return per-group feature mappings for one RGB or grayscale image."""
    groups = {
        group: extractor(image)
        for group, extractor in FEATURE_EXTRACTORS.items()
    }
    all_names = [
        name
        for features in groups.values()
        for name in features
    ]
    if len(all_names) != len(set(all_names)):
        raise RuntimeError("Feature names must be unique across feature groups.")
    return groups


def flatten_feature_groups(groups: Mapping[str, Mapping[str, float]]) -> FeatureMap:
    """Flatten group mappings into a single name-to-value feature vector."""
    flattened: FeatureMap = {}
    for group_features in groups.values():
        overlap = flattened.keys() & group_features.keys()
        if overlap:
            raise ValueError(f"Duplicate feature names found: {sorted(overlap)}")
        flattened.update(group_features)
    return flattened


def extract_all_features(image: np.ndarray) -> FeatureMap:
    """Extract and flatten FFT, noise, wavelet, texture, edge, and color groups."""
    return flatten_feature_groups(extract_feature_groups(image))
