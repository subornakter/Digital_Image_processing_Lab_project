"""Tests for repeatable robustness and frequency-domain transforms."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.diagnostics import (
    _internal_holdout_records,
    _transform,
)
from src.dataset import ImageRecord


class DiagnosticTransformTests(unittest.TestCase):
    def test_corruption_and_frequency_transforms_preserve_image_shape(self) -> None:
        rows, columns = np.indices((64, 64))
        plane = ((rows * 3 + columns * 5) % 256).astype(np.uint8)
        image = np.stack((plane, np.roll(plane, 3, axis=0), plane), axis=2)

        for condition in (
            "clean",
            "jpeg_q90",
            "jpeg_q70",
            "jpeg_q50",
            "gaussian_blur",
            "resize_75_percent",
            "gaussian_noise",
            "fft_low_pass",
            "fft_high_pass",
            "fft_band_pass",
        ):
            with self.subTest(condition=condition):
                transformed = _transform(image, condition, seed=7)
                self.assertEqual(transformed.shape, image.shape)
                self.assertEqual(transformed.dtype, np.uint8)

        first = _transform(image, "gaussian_noise", seed=7)
        second = _transform(image, "gaussian_noise", seed=7)
        np.testing.assert_array_equal(first, second)

    def test_internal_holdout_preserves_both_classes_deterministically(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            for label in ("real", "fake"):
                for index in range(20):
                    records.append(ImageRecord(root / f"{label}-{index}.png", label))

            first = _internal_holdout_records(records, seed=42)
            second = _internal_holdout_records(records, seed=42)

        self.assertEqual([item.path for item in first], [item.path for item in second])
        self.assertEqual({item.label for item in first}, {"real", "fake"})
        self.assertEqual(len(first), 6)


if __name__ == "__main__":
    unittest.main()
