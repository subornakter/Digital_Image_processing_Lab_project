"""Tests for dataset path registration and CLI/report wiring."""

import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import src.dataset as dataset
import src.download_data as downloader
from main import (
    _effective_jpeg_quality,
    _validate_real_mode,
    _validate_reencode_quality,
    build_parser,
)
from src.reporting import write_experiment_summary


class CliTests(unittest.TestCase):
    """Keep downloads discoverable and CLI output reproducible."""

    def test_kaggle_cache_path_is_reused_by_dataset_loader(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kaggle_root = root / "kaggle-cache"
            for class_name, value in (("REAL", 40), ("FAKE", 210)):
                class_dir = kaggle_root / "train" / class_name
                class_dir.mkdir(parents=True)
                image_path = class_dir / "sample.png"
                self.assertTrue(
                    cv2.imwrite(
                        str(image_path),
                        np.full((32, 32, 3), value, dtype=np.uint8),
                    )
                )

            marker_dir = root / "data" / ".dataset_paths"
            with (
                patch.object(downloader, "DATASET_PATHS_DIR", marker_dir),
                patch.object(
                    downloader.kagglehub,
                    "dataset_download",
                    return_value=str(kaggle_root),
                ),
            ):
                self.assertEqual(downloader.download_dataset("cifake"), kaggle_root)

            with (
                patch.object(dataset, "DATA_DIR", root / "data"),
                patch.object(dataset, "DATASET_PATHS_DIR", marker_dir),
            ):
                records = dataset.load_dataset(
                    "cifake",
                    subset_per_class=1,
                )

            self.assertEqual({record.label for record in records}, {"real", "fake"})
            self.assertEqual(len(records), 2)

    def test_dataset_loader_keeps_official_splits_separate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for split, value in (("train", 40), ("test", 210)):
                for class_name in ("REAL", "FAKE"):
                    class_dir = root / split / class_name
                    class_dir.mkdir(parents=True)
                    self.assertTrue(
                        cv2.imwrite(
                            str(class_dir / "sample.png"),
                            np.full((32, 32, 3), value, dtype=np.uint8),
                        )
                    )

            training = dataset.load_dataset(
                "cifake",
                dataset_root=root,
                subset_per_class=1,
                split="train",
            )
            testing = dataset.load_dataset(
                "cifake",
                dataset_root=root,
                subset_per_class=1,
                split="test",
            )

        self.assertEqual({record.path.parts[-3] for record in training}, {"train"})
        self.assertEqual({record.path.parts[-3] for record in testing}, {"test"})

    def test_biggan_download_uses_huggingface_provider(self) -> None:
        destination = Path("biggan-sample")
        with patch.object(
            downloader,
            "_download_huggingface_sample",
            return_value=destination,
        ) as download:
            result = downloader.download_dataset("biggan")

        self.assertEqual(result, destination)
        download.assert_called_once()
        self.assertEqual(download.call_args.args[0], "biggan")
        self.assertEqual(download.call_args.args[1].provider, "huggingface")

    def test_general_profile_is_registered_and_is_configurable(self) -> None:
        general = dataset.get_dataset_config("general")
        self.assertEqual(general.image_size, 128)
        self.assertEqual(general.slug, "Rajarshi-Roy-research/Defactify_Image_Dataset")
        self.assertEqual(general.provider, "huggingface")
        self.assertEqual(general.source_config, "default")

    def test_general_cli_supports_audit_and_generator_holdout(self) -> None:
        parser = build_parser()
        audit_args = parser.parse_args(
            [
                "audit",
                "--dataset",
                "general",
                "--reencode-jpeg-quality",
                "90",
            ]
        )
        train_args = parser.parse_args(
            [
                "train",
                "--dataset",
                "general",
                "--holdout-generator",
                "SDXL",
                "--reencode-jpeg-quality",
                "90",
            ]
        )
        self.assertEqual(audit_args.reencode_jpeg_quality, 90)
        self.assertEqual(train_args.holdout_generator, "SDXL")
        self.assertEqual(_effective_jpeg_quality("general", None), 90)

    def test_genimage_sample_materializes_balanced_labelled_images(self) -> None:
        fake_image = BytesIO()
        Image.new("RGB", (4, 4), "blue").save(fake_image, format="PNG")
        rows = [
            {"label": 0, "image": Image.new("RGB", (4, 4), "red")},
            {"label": 1, "image": fake_image.getvalue()},
            {"label": 1, "image": Image.new("RGB", (4, 4), "green")},
            {"label": 0, "image": Image.new("RGB", (4, 4), "yellow")},
            {"label": 1, "image": Image.new("RGB", (4, 4), "black")},
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            counts = downloader._materialize_balanced_images(
                rows,
                root,
                sample_per_class=2,
            )

            self.assertEqual(counts, {"real": 2, "fake": 2})
            self.assertEqual(len(list((root / "train" / "real").glob("*.png"))), 2)
            self.assertEqual(len(list((root / "train" / "fake").glob("*.png"))), 2)

    def test_experiments_accepts_explicit_roots_and_full_dataset_mode(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "experiments",
                "--full-dataset",
                "--dataset-root",
                "cifake=D:\\datasets\\cifake",
                "--dataset-root",
                "highres_faces=D:\\datasets\\faces",
            ]
        )

        self.assertTrue(args.full_dataset)
        self.assertEqual(
            dict(args.dataset_root),
            {
                "cifake": Path("D:/datasets/cifake"),
                "highres_faces": Path("D:/datasets/faces"),
            },
        )

    def test_deep_training_cli_defaults_to_cifake(self) -> None:
        args = build_parser().parse_args(["train-deep"])

        self.assertEqual(args.dataset, "cifake")
        self.assertEqual(args.epochs, 8)
        self.assertEqual(args.batch_size, 128)

    def test_prediction_and_external_test_default_to_balanced(self) -> None:
        parser = build_parser()
        prediction = parser.parse_args(
            ["predict", "--dataset", "cifake", "--image", "sample.png"]
        )
        external = parser.parse_args(
            ["external-test", "--dir", "external_test"]
        )

        self.assertEqual(prediction.sensitivity, "balanced")
        self.assertEqual(external.sensitivity, "balanced")
        self.assertEqual(external.external_dir, Path("external_test"))

    def test_bias_audit_and_jpeg_reencode_options_parse(self) -> None:
        parser = build_parser()

        audit_defaults = parser.parse_args(["audit", "--dataset", "biggan"])
        audit_args = parser.parse_args(
            [
                "audit",
                "--dataset",
                "biggan",
                "--real-mode",
                "downscale",
                "--reencode-jpeg-quality",
                "90",
            ]
        )
        train_args = parser.parse_args(
            [
                "train",
                "--dataset",
                "highres_faces",
                "--reencode-jpeg-quality",
                "90",
            ]
        )
        biggan_train_args = parser.parse_args(
            [
                "train",
                "--dataset",
                "biggan",
                "--real-mode",
                "downscale",
                "--set-active",
            ]
        )

        self.assertEqual(audit_defaults.real_mode, "crop")
        self.assertEqual(audit_defaults.reencode_jpeg_quality, 90)
        self.assertEqual(audit_args.command, "audit")
        self.assertEqual(audit_args.real_mode, "downscale")
        self.assertEqual(audit_args.reencode_jpeg_quality, 90)
        self.assertEqual(train_args.reencode_jpeg_quality, 90)
        self.assertEqual(biggan_train_args.real_mode, "downscale")
        self.assertTrue(biggan_train_args.set_active)
        _validate_reencode_quality(train_args.dataset, train_args.reencode_jpeg_quality)
        with self.assertRaisesRegex(ValueError, "supported only for biggan"):
            _validate_reencode_quality("cifake", 90)
        _validate_real_mode("biggan", "downscale")
        with self.assertRaisesRegex(ValueError, "only for biggan"):
            _validate_real_mode("cifake", "downscale")
        self.assertEqual(_effective_jpeg_quality("biggan", None), 90)
        self.assertIsNone(_effective_jpeg_quality("highres_faces", None))

    def test_summary_writes_measured_tables_without_optional_packages(self) -> None:
        from src import reporting

        datasets = ("cifake", "highres_faces")
        metrics = {
            "best_model": "random_forest",
            "test": {
                "sample_count": 8,
                "accuracy": 0.75,
                "precision": 0.8,
                "recall": 0.7,
                "f1": 0.74,
                "roc_auc": 0.82,
            },
        }
        results = {
            "evaluations": {dataset_id: metrics for dataset_id in datasets},
            "ablations": {
                dataset_id: pd.DataFrame(
                    [
                        {
                            "crop_size": 32,
                            "feature_group": "fft",
                            "accuracy": 0.75,
                        }
                    ]
                )
                for dataset_id in datasets
            },
            "resolution_study": pd.DataFrame(
                [{"crop_size": 32, "feature_group": "fft", "accuracy": 0.75}]
            ),
            "cross_dataset_generalization": pd.DataFrame(
                [
                    {
                        "train_dataset": "cifake",
                        "test_dataset": "highres_faces",
                        "in_domain_accuracy": 0.75,
                        "cross_dataset_accuracy": 0.5,
                        "accuracy_drop": 0.25,
                    }
                ]
            ),
        }
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(reporting, "RESULTS_DIR", Path(temporary)):
                summary_path = write_experiment_summary(results, datasets)
            summary = summary_path.read_text(encoding="utf-8")

        self.assertIn("140K High-Resolution Faces", summary)
        self.assertIn("75.0%", summary)
        self.assertIn("Feature-group ablation", summary)
        self.assertIn("Cross-dataset transfer", summary)

    def test_jpeg_reencode_report_shows_before_and_after_metrics(self) -> None:
        from src import reporting

        evaluation = {
            "best_model": "logistic_regression",
            "evaluation_split": "fixed holdout",
            "test": {
                "sample_count": 20,
                "accuracy": 0.65,
                "precision": 0.7,
                "recall": 0.6,
                "f1": 0.64,
                "roc_auc": 0.72,
            },
        }
        reencoded = {
            **evaluation,
            "test": {**evaluation["test"], "accuracy": 0.8},
        }

        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(reporting, "RESULTS_DIR", Path(temporary)):
                report_path = reporting.record_reencode_jpeg_comparison(
                    "biggan",
                    90,
                    evaluation,
                    reencoded,
                )
            report = report_path.read_text(encoding="utf-8")

        self.assertIn("Original encoding", report)
        self.assertIn("JPEG q90", report)
        self.assertIn("65.0%", report)
        self.assertIn("80.0%", report)


if __name__ == "__main__":
    unittest.main()
