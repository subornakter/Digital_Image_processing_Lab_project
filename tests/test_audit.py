"""Tests for source-metadata bias auditing."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.audit import run_bias_audit, run_processed_biggan_audit
from src.dataset import ImageRecord
from src.general_audit import run_general_audit


class BiasAuditTests(unittest.TestCase):
    def test_general_audit_reports_generators_and_audit_status(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            rng = np.random.default_rng(42)
            generators = ("SD21", "SDXL")
            for label, generator in (
                ("real", "MS_COCO"),
                ("fake", "SD21"),
                ("fake", "SDXL"),
            ):
                for index in range(8):
                    image = rng.integers(
                        0, 256, size=(160, 160, 3), dtype=np.uint8
                    )
                    path = root / f"{generator}-{index}.png"
                    Image.fromarray(image).save(path)
                    records.append(ImageRecord(path, label, generator))

            report = run_general_audit(
                records,
                jpeg_quality=90,
                output_json=root / "audit.json",
                output_markdown=root / "audit.md",
            )

            self.assertTrue((root / "audit.json").is_file())
            self.assertTrue((root / "audit.md").is_file())

        self.assertEqual(report["dataset_id"], "general")
        self.assertIn("generators", report)
        self.assertIn("source_metadata_shortcut_baseline", report)
        self.assertIn("processed_image_shortcut_baseline", report)
        self.assertIn(report["status"], ("reliable", "shortcut-affected"))
    def test_audit_reports_class_distributions_and_shortcut_warning(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            for label, extension, size, quality in (
                ("real", ".png", 32, None),
                ("fake", ".jpg", 64, 90),
            ):
                for index in range(12):
                    image = Image.fromarray(
                        np.random.default_rng(index).integers(
                            0,
                            256,
                            size=(size, size, 3),
                            dtype=np.uint8,
                        ),
                    )
                    path = root / f"{label}-{index}{extension}"
                    if quality is None:
                        image.save(path)
                    else:
                        image.save(path, quality=quality)
                    records.append(ImageRecord(path, label))

            report_path = root / "report.json"
            report = run_bias_audit("biggan", records, report_path)

            self.assertEqual(report["per_class"]["real"]["format_distribution"], {"png": 12})
            self.assertEqual(report["per_class"]["fake"]["format_distribution"], {"jpeg": 12})
            self.assertEqual(
                report["per_class"]["fake"]["dimension_distribution"],
                {"64x64": 12},
            )
            self.assertEqual(
                report["per_class"]["fake"]["numeric_confounder_summary"][
                    "jpeg_quality_estimate"
                ]["mean"],
                90.0,
            )
            self.assertGreaterEqual(
                report["shortcut_baseline"]["test_accuracy"],
                0.6,
            )
            self.assertTrue(report["shortcut_baseline"]["warning"])
            self.assertTrue(report_path.is_file())

    def test_processed_biggan_audit_trains_two_shortcut_models_and_saves_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            rng = np.random.default_rng(42)
            for label in ("real", "fake"):
                for index in range(12):
                    if label == "real":
                        height, width = 150 + index, 180 + index
                    else:
                        height, width = 128, 128
                    image = rng.integers(
                        0,
                        256,
                        size=(height, width, 3),
                        dtype=np.uint8,
                    )
                    path = root / f"{label}-{index}.png"
                    Image.fromarray(image).save(path)
                    records.append(ImageRecord(path, label))

            json_path = root / "audit_processed.json"
            markdown_path = root / "audit_processed.md"
            report = run_processed_biggan_audit(
                records,
                real_mode="downscale",
                jpeg_quality=90,
                output_json=json_path,
                output_markdown=markdown_path,
            )
            self.assertTrue(json_path.is_file())
            self.assertTrue(markdown_path.is_file())
            self.assertIn("Processed-Image Shortcut Audit", markdown_path.read_text())

        self.assertEqual(report["real_mode"], "downscale")
        self.assertEqual(report["reencode_jpeg_quality"], 90)
        self.assertIn("original_aspect_ratio", report["feature_columns"])
        self.assertIn("reencoded_jpeg_bytes", report["feature_columns"])
        self.assertEqual(
            set(report["models"]),
            {"LogisticRegression", "RandomForestClassifier"},
        )
        for metrics in report["models"].values():
            self.assertGreaterEqual(metrics["accuracy"], 0.0)
            self.assertLessEqual(metrics["accuracy"], 1.0)
            self.assertGreaterEqual(metrics["roc_auc"], 0.0)
            self.assertLessEqual(metrics["roc_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
