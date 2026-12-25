"""Tests for stateless DIP Lab image operations."""

import base64
import unittest

import cv2
import numpy as np

from src.dip_lab import run_dip_operation


class DipLabTests(unittest.TestCase):
    def setUp(self) -> None:
        rows, columns = np.indices((96, 96))
        pattern = ((rows * 3 + columns * 5) % 256).astype(np.uint8)
        self.image = np.stack((pattern, np.roll(pattern, 4, axis=0), pattern), axis=2)

    def test_spatial_edge_and_frequency_outputs_are_encoded_images(self) -> None:
        for operation in (
            "gaussian",
            "median",
            "bilateral",
            "nlm_denoise",
            "sobel",
            "laplacian",
            "canny",
            "fft_low_pass",
            "fft_high_pass",
            "fft_band_pass",
            "wavelet",
            "noise_residual",
        ):
            with self.subTest(operation=operation):
                result = run_dip_operation(self.image, operation)
                decoded = cv2.imdecode(
                    np.frombuffer(
                        base64.b64decode(result["image_png"]),
                        dtype=np.uint8,
                    ),
                    cv2.IMREAD_UNCHANGED,
                )
                self.assertIsNotNone(decoded)
                self.assertEqual(result["dimensions"], {"width": 96, "height": 96})
                if operation.startswith("fft_"):
                    self.assertIn("mask_png", result)

    def test_non_local_means_reduces_noise_in_a_flat_region(self) -> None:
        clean = np.full((64, 64, 3), 127, dtype=np.uint8)
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 20, clean.shape)
        noisy = np.clip(clean.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        result = run_dip_operation(noisy, "nlm_denoise", denoise_strength=15)
        denoised_bgr = cv2.imdecode(
            np.frombuffer(base64.b64decode(result["image_png"]), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        denoised_rgb = cv2.cvtColor(denoised_bgr, cv2.COLOR_BGR2RGB)
        input_error = np.mean((noisy.astype(np.float32) - clean) ** 2)
        output_error = np.mean((denoised_rgb.astype(np.float32) - clean) ** 2)

        self.assertLess(output_error, input_error)

    def test_histogram_equalization_returns_before_and_after_histograms(self) -> None:
        result = run_dip_operation(self.image, "histogram_equalization")

        self.assertEqual(len(result["histogram_before"]), 256)
        self.assertEqual(len(result["histogram_after"]), 256)
        self.assertEqual(sum(result["histogram_before"]), 96 * 96)

    def test_spatial_filter_preserves_rgb_channel_order(self) -> None:
        red_image = np.zeros((16, 16, 3), dtype=np.uint8)
        red_image[:, :, 0] = 255

        result = run_dip_operation(red_image, "gaussian", kernel_size=3)
        decoded_bgr = cv2.imdecode(
            np.frombuffer(base64.b64decode(result["image_png"]), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)

        np.testing.assert_array_equal(decoded_rgb[8, 8], [255, 0, 0])

    def test_invalid_operation_parameters_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "odd number"):
            run_dip_operation(self.image, "gaussian", kernel_size=4)
        with self.assertRaisesRegex(ValueError, "cutoffs"):
            run_dip_operation(
                self.image,
                "fft_band_pass",
                low_cut=0.3,
                high_cut=0.2,
            )
        with self.assertRaisesRegex(ValueError, "Canny thresholds"):
            run_dip_operation(
                self.image,
                "canny",
                canny_low=150,
                canny_high=50,
            )
        with self.assertRaisesRegex(ValueError, "Noise reduction strength"):
            run_dip_operation(
                self.image,
                "nlm_denoise",
                denoise_strength=0,
            )


if __name__ == "__main__":
    unittest.main()
