"""Tests for user-supplied external profile evaluation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from config import DATASETS
from src.external_test import run_external_test


class ExternalTestTests(unittest.TestCase):
    def test_external_test_reports_each_profile_and_failure_gallery(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for class_name, value in (("real", 20), ("ai", 10)):
                class_dir = root / "external" / class_name
                class_dir.mkdir(parents=True)
                self.assertTrue(
                    cv2.imwrite(
                        str(class_dir / "sample.png"),
                        np.full((32, 32, 3), value, dtype=np.uint8),
                    )
                )
            model_metadata = {
                "crop_size": 4,
                "model_type": "pytorch_cnn",
                "best_model": "fixture",
                "thresholds": {"balanced": 0.5, "high_recall": 0.5},
            }

            def score(crop: np.ndarray, model: object, metadata: dict) -> tuple[float, dict]:
                return (0.9 if int(crop.mean()) > 100 else 0.1), {}

            with (
                patch("src.external_test.RESULTS_DIR", root / "results"),
                patch(
                    "src.external_test._load_model_metadata",
                    return_value=(object(), model_metadata),
                ),
                patch("src.external_test._score_crop", side_effect=score),
            ):
                report = run_external_test(root / "external")

            self.assertEqual(set(report["profiles"]), set(DATASETS))
            for result in report["profiles"].values():
                self.assertEqual(result["sample_count"], 2)
                self.assertEqual(result["confusion_matrix"], [[1, 0], [1, 0]])
                self.assertEqual(result["fake_recall"], 0.0)
                self.assertEqual(result["failure_count"], 1)
                self.assertTrue(Path(result["failure_gallery"][0]["thumbnail"]).is_file())
                self.assertIn("small external set", result["protocol_label"])
            self.assertTrue(Path(report["report_path"]).is_file())
            saved_report = json.loads(Path(report["report_path"]).read_text(encoding="utf-8"))
            self.assertEqual(saved_report["sample_count"], 2)

    def test_external_test_requires_both_labeled_folders(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "real").mkdir()

            with self.assertRaisesRegex(FileNotFoundError, "ai"):
                run_external_test(root)


if __name__ == "__main__":
    unittest.main()
