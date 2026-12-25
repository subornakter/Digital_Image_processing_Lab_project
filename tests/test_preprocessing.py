"""Tests for optional preprocessing transformations."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.preprocessing import (
    center_crop,
    prepare_inference_image,
    preprocess_biggan_image,
    prepare_general_rgb,
    preprocess_image,
    read_rgb,
    reencode_rgb_as_jpeg,
)


class PreprocessingTests(unittest.TestCase):
    def test_jpeg_reencoding_is_applied_before_center_crop(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.png"
            source = np.random.default_rng(42).integers(
                0,
                256,
                size=(48, 48, 3),
                dtype=np.uint8,
            )
            self.assertTrue(cv2.imwrite(str(path), source))

            original = preprocess_image(path, crop_size=32)
            reencoded = preprocess_image(
                path,
                crop_size=32,
                reencode_jpeg_quality=10,
            )

        self.assertIsNotNone(original)
        self.assertIsNotNone(reencoded)
        self.assertEqual(reencoded.shape, (32, 32, 3))
        self.assertFalse(np.array_equal(original, reencoded))

    def test_jpeg_quality_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 0 and 100"):
            reencode_rgb_as_jpeg(
                np.zeros((2, 2, 3), dtype=np.uint8),
                quality=101,
            )

    def test_cifake_inference_area_downscales_whole_image_without_upscaling(self) -> None:
        source = np.random.default_rng(42).integers(
            0,
            256,
            size=(64, 80, 3),
            dtype=np.uint8,
        )

        result = prepare_inference_image(source, "cifake", 32)
        too_small = prepare_inference_image(source[:16, :16], "cifake", 32)

        expected = cv2.resize(
            source,
            (32, 32),
            interpolation=cv2.INTER_AREA,
        )
        self.assertTrue(np.array_equal(result, expected))
        self.assertEqual(result.shape, (32, 32, 3))
        self.assertIsNone(too_small)

    def test_biggan_downscale_processes_real_whole_image_and_keeps_fake_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            real_path = root / "real.png"
            fake_path = root / "fake.png"
            real_rgb = np.random.default_rng(42).integers(
                0, 256, size=(180, 240, 3), dtype=np.uint8
            )
            fake_rgb = np.random.default_rng(43).integers(
                0, 256, size=(128, 128, 3), dtype=np.uint8
            )
            self.assertTrue(
                cv2.imwrite(
                    str(real_path),
                    cv2.cvtColor(real_rgb, cv2.COLOR_RGB2BGR),
                )
            )
            self.assertTrue(
                cv2.imwrite(
                    str(fake_path),
                    cv2.cvtColor(fake_rgb, cv2.COLOR_RGB2BGR),
                )
            )

            expected_real = cv2.resize(
                read_rgb(real_path),
                (128, 128),
                interpolation=cv2.INTER_AREA,
            )
            processed_real = preprocess_biggan_image(
                real_path, "real", real_mode="downscale", jpeg_quality=90
            )
            processed_fake = preprocess_biggan_image(
                fake_path, "fake", real_mode="downscale", jpeg_quality=90
            )
            expected_fake = reencode_rgb_as_jpeg(read_rgb(fake_path), 90)

        self.assertIsNotNone(processed_real)
        self.assertIsNotNone(processed_fake)
        np.testing.assert_array_equal(
            processed_real.image,
            reencode_rgb_as_jpeg(expected_real, 90),
        )
        np.testing.assert_array_equal(processed_fake.image, expected_fake)
        self.assertEqual(processed_fake.image.shape, (128, 128, 3))
        self.assertGreater(processed_fake.jpeg_size_bytes, 0)

    def test_biggan_downscale_skips_real_images_with_short_side_below_128(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "small.png"
            self.assertTrue(
                cv2.imwrite(
                    str(path),
                    np.full((100, 200, 3), 127, dtype=np.uint8),
                )
            )

            processed = preprocess_biggan_image(
                path, "real", real_mode="downscale", jpeg_quality=90
            )

        self.assertIsNone(processed)

    def test_biggan_crop_is_jpeg_encoded_after_center_crop(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "large.png"
            source_rgb = np.random.default_rng(44).integers(
                0, 256, size=(160, 180, 3), dtype=np.uint8
            )
            self.assertTrue(
                cv2.imwrite(
                    str(path),
                    cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR),
                )
            )

            actual = preprocess_biggan_image(
                path, "real", real_mode="crop", jpeg_quality=75
            )
            expected_crop = center_crop(read_rgb(path), 128)

        self.assertIsNotNone(actual)
        np.testing.assert_array_equal(
            actual.image,
            reencode_rgb_as_jpeg(expected_crop, 75),
        )

    def test_general_inference_center_crops_before_jpeg_encoding(self) -> None:
        source = np.random.default_rng(45).integers(
            0, 256, size=(160, 180, 3), dtype=np.uint8
        )
        crop = center_crop(source, 128)

        processed = prepare_general_rgb(source, 128, 90)

        self.assertIsNotNone(processed)
        np.testing.assert_array_equal(
            processed.image,
            reencode_rgb_as_jpeg(crop, 90),
        )
        self.assertIsNone(prepare_general_rgb(source[:100], 128, 90))


if __name__ == "__main__":
    unittest.main()
