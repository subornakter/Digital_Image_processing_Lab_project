"""Focused tests for fixed-schema DIP feature extraction."""

import unittest
import warnings

import numpy as np

from src.features.extractor import extract_all_features, extract_feature_groups


class FeatureExtractionTests(unittest.TestCase):
    """Verify feature vectors stay usable for low-resolution inputs."""

    def test_schema_is_stable_across_image_sizes(self) -> None:
        expected_names = None
        expected_groups = {"fft", "noise", "wavelet", "texture", "edge", "color"}
        for size in (1, 2, 32, 64, 128):
            image = np.random.default_rng(size).integers(
                0,
                256,
                size=(size, size, 3),
                dtype=np.uint8,
            )
            groups = extract_feature_groups(image)
            self.assertEqual(set(groups), expected_groups)
            names = tuple(extract_all_features(image))
            if expected_names is None:
                expected_names = names
            self.assertEqual(names, expected_names)
            self.assertTrue(
                np.isfinite(np.asarray(list(extract_all_features(image).values()))).all()
            )

    def test_constant_image_has_finite_features_without_runtime_warnings(self) -> None:
        image = np.full((32, 32, 3), 127, dtype=np.uint8)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            features = extract_all_features(image)
        self.assertTrue(np.isfinite(np.asarray(list(features.values()))).all())


if __name__ == "__main__":
    unittest.main()
