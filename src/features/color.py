"""RGB/HSV histogram and channel-statistics features.

Color histograms describe the distribution of channel intensities without
requiring pixel alignment. RGB-to-HSV separates hue and saturation from
brightness, while entropy and inter-channel correlations measure color
complexity and coupling. Synthetic image pipelines may exhibit distinctive
palette, saturation, or channel-correlation distributions.
"""

from typing import Dict, Tuple

import cv2
import numpy as np

from src.features._utils import to_uint8_rgb


HISTOGRAM_BINS = 16
_CHANNELS: Tuple[str, ...] = ("red", "green", "blue")
_HSV_CHANNELS: Tuple[str, ...] = ("hue", "saturation", "value")
_PAIRS: Tuple[Tuple[int, int, str], ...] = (
    (0, 1, "red_green"),
    (0, 2, "red_blue"),
    (1, 2, "green_blue"),
)


def extract_color_features(image: np.ndarray) -> Dict[str, float]:
    """Extract normalized RGB/HSV histograms, channel entropy, and correlations."""
    rgb = to_uint8_rgb(image)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    features: Dict[str, float] = {}
    channels = [rgb[:, :, index] for index in range(3)]
    hsv_channels = [hsv[:, :, index] for index in range(3)]
    ranges = ((0, 256), (0, 256), (0, 256))
    hsv_ranges = ((0, 180), (0, 256), (0, 256))

    for name, channel, value_range in zip(_CHANNELS, channels, ranges):
        histogram, _ = np.histogram(
            channel, bins=HISTOGRAM_BINS, range=value_range, density=False
        )
        histogram = histogram.astype(np.float64)
        histogram /= max(float(histogram.sum()), 1.0)
        features[f"rgb_{name}_entropy"] = float(
            -np.sum(histogram[histogram > 0] * np.log2(histogram[histogram > 0]))
        )
        for index, value in enumerate(histogram):
            features[f"rgb_{name}_hist_{index}"] = float(value)

    for name, channel, value_range in zip(_HSV_CHANNELS, hsv_channels, hsv_ranges):
        histogram, _ = np.histogram(
            channel, bins=HISTOGRAM_BINS, range=value_range, density=False
        )
        histogram = histogram.astype(np.float64)
        histogram /= max(float(histogram.sum()), 1.0)
        features[f"hsv_{name}_entropy"] = float(
            -np.sum(histogram[histogram > 0] * np.log2(histogram[histogram > 0]))
        )
        for index, value in enumerate(histogram):
            features[f"hsv_{name}_hist_{index}"] = float(value)

    flattened = [channel.astype(np.float64).ravel() for channel in channels]
    for first, second, name in _PAIRS:
        if np.std(flattened[first]) < 1e-12 or np.std(flattened[second]) < 1e-12:
            correlation = 0.0
        else:
            correlation = float(np.corrcoef(flattened[first], flattened[second])[0, 1])
        features[f"rgb_correlation_{name}"] = float(
            np.nan_to_num(correlation, nan=0.0)
        )
    # Generated-image pipelines can create unnaturally coupled channels.
    return features
