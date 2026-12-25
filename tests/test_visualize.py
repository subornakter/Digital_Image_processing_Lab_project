"""Focused tests for saved side-by-side spectral figures."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

import src.visualize as visualize
from src.dataset import ImageRecord


class SpectralVisualizationTests(unittest.TestCase):
    """Verify per-class spectra and comparison plots are persisted."""

    def test_average_spectra_are_saved_per_dataset_and_side_by_side(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            for label, base in (("real", 40), ("fake", 210)):
                for index in range(2):
                    path = root / f"{label}_{index}.png"
                    image = np.full(
                        (32, 32, 3),
                        base + index,
                        dtype=np.uint8,
                    )
                    self.assertTrue(cv2.imwrite(str(path), image))
                    records.append(ImageRecord(path, label))

            results_root = root / "results"
            with patch.object(visualize, "RESULTS_DIR", results_root):
                comparison_path = visualize.plot_average_spectra(
                    {"dataset-a": records, "dataset-b": records},
                    {"dataset-a": 32, "dataset-b": 32},
                    max_per_class=2,
                )

            self.assertTrue(comparison_path.is_file())
            self.assertTrue(
                (results_root / "dataset-a" / "spectral_analysis.png").is_file()
            )
            self.assertTrue(
                (results_root / "dataset-b" / "spectral_analysis.png").is_file()
            )
            self.assertTrue(
                (results_root / "dataset-a" / "spectral_summary.csv").is_file()
            )
            self.assertTrue(
                (results_root / "dataset-b" / "average_fft_spectra.npz").is_file()
            )
            self.assertTrue(
                (results_root / "comparison" / "spectral_summary.csv").is_file()
            )


if __name__ == "__main__":
    unittest.main()
