"""Focused tests for feature-table caching."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.dataset import ImageRecord
from src.experiments import (
    _cache_path,
    _groupwise_permutation_importance,
    extract_feature_table,
    run_resolution_study,
    _training_output_paths,
)


class FeatureCacheTests(unittest.TestCase):
    """Ensure cached features are reusable without re-extracting images."""

    def test_feature_table_round_trips_through_cache(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache_root = root / "features"
            records = []
            for label, color in (("real", 32), ("fake", 220)):
                for index in range(2):
                    image = np.full((32, 32, 3), color + index, dtype=np.uint8)
                    image_path = root / f"{label}_{index}.png"
                    self.assertTrue(cv2.imwrite(str(image_path), image))
                    records.append(ImageRecord(image_path, label))

            with patch("src.experiments.FEATURES_DIR", cache_root):
                first = extract_feature_table(
                    "cache-fixture",
                    records,
                    crop_size=32,
                    n_jobs=1,
                )
                with patch(
                    "src.experiments._extract_record_features",
                    side_effect=AssertionError("cache should avoid recomputation"),
                ):
                    second = extract_feature_table(
                        "cache-fixture",
                        records,
                        crop_size=32,
                        n_jobs=1,
                    )
                    features, labels, groups, cached_records = extract_feature_table(
                        "cache-fixture",
                        records,
                        crop_size=32,
                        n_jobs=1,
                        return_records=True,
                    )

            self.assertTrue(first[0].equals(second[0]))
            np.testing.assert_array_equal(first[1], second[1])
            self.assertEqual(first[2], second[2])
            self.assertTrue(first[0].equals(features))
            np.testing.assert_array_equal(first[1], labels)
            self.assertEqual(first[2], groups)
            self.assertEqual(cached_records, records)

    def test_jpeg_quality_is_part_of_feature_cache_identity(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.png"
            self.assertTrue(
                cv2.imwrite(
                    str(path),
                    np.full((32, 32, 3), 127, dtype=np.uint8),
                )
            )
            records = [ImageRecord(path, "real")]

            original = _cache_path("fixture", records, 32)
            quality_90 = _cache_path(
                "fixture",
                records,
                32,
                reencode_jpeg_quality=90,
            )
            quality_70 = _cache_path(
                "fixture",
                records,
                32,
                reencode_jpeg_quality=70,
            )

        self.assertNotEqual(original, quality_90)
        self.assertNotEqual(quality_90, quality_70)

    def test_biggan_cache_identity_includes_real_mode_and_jpeg_quality(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.png"
            self.assertTrue(
                cv2.imwrite(
                    str(path),
                    np.full((160, 180, 3), 127, dtype=np.uint8),
                )
            )
            records = [ImageRecord(path, "real")]

            crop = _cache_path(
                "biggan",
                records,
                128,
                reencode_jpeg_quality=90,
                real_mode="crop",
            )
            crop_default_quality = _cache_path(
                "biggan",
                records,
                128,
                real_mode="crop",
            )
            downscale = _cache_path(
                "biggan",
                records,
                128,
                reencode_jpeg_quality=90,
                real_mode="downscale",
            )
            different_quality = _cache_path(
                "biggan",
                records,
                128,
                reencode_jpeg_quality=80,
                real_mode="downscale",
            )

        self.assertNotEqual(crop, downscale)
        self.assertEqual(crop, crop_default_quality)
        self.assertNotEqual(downscale, different_quality)

    def test_biggan_variant_training_does_not_target_active_model_by_default(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch("src.experiments.MODELS_DIR", root / "models"),
                patch("src.experiments.RESULTS_DIR", root / "results"),
            ):
                variant_model_dir, metrics_path, _ = _training_output_paths(
                    "biggan",
                    "downscale",
                    90,
                    set_active=False,
                )
                active_model_dir, active_metrics_path, _ = _training_output_paths(
                    "biggan",
                    "downscale",
                    90,
                    set_active=True,
                )

        self.assertEqual(
            variant_model_dir,
            root / "models" / "biggan" / "variants" / "downscale_jpeg90",
        )
        self.assertEqual(active_model_dir, root / "models" / "biggan")
        self.assertNotEqual(variant_model_dir, active_model_dir)
        self.assertEqual(
            metrics_path,
            root / "results" / "biggan" / "metrics_downscale_jpeg90.json",
        )
        self.assertEqual(active_metrics_path, metrics_path)

    def test_groupwise_permutation_importance_ranks_predictive_validation_features(self) -> None:
        rng = np.random.default_rng(42)
        train_labels = np.tile([0, 1], 300)
        validation_labels = np.tile([0, 1], 150)
        train_features = pd.DataFrame(
            {
                "signal": train_labels + rng.normal(0, 0.2, len(train_labels)),
                "noise": rng.normal(size=len(train_labels)),
            }
        )
        validation_features = pd.DataFrame(
            {
                "signal": validation_labels + rng.normal(
                    0, 0.2, len(validation_labels)
                ),
                "noise": rng.normal(size=len(validation_labels)),
            }
        )
        estimator = LogisticRegression().fit(train_features, train_labels)

        importance = _groupwise_permutation_importance(
            estimator,
            validation_features,
            validation_labels,
            {"frequency": ["signal"], "noise": ["noise"]},
            seed=42,
            repeats=5,
        )

        self.assertEqual(importance[0]["group"], "frequency")
        self.assertGreater(importance[0]["score"], importance[1]["score"])
        self.assertEqual(
            importance[0]["method"],
            "validation_group_permutation_roc_auc",
        )
        self.assertEqual(importance[0]["validation_sample_count"], 300)

    def test_resolution_study_keeps_default_ablation_table(self) -> None:
        rng = np.random.default_rng(42)
        labels = np.repeat(["real", "fake"], 15)
        features = pd.DataFrame(
            rng.normal(size=(30, 6)),
            columns=[f"feature_{index}" for index in range(6)],
        )
        groups = {
            "fft": ["feature_0", "feature_1", "feature_2"],
            "noise": ["feature_3", "feature_4", "feature_5"],
        }

        with TemporaryDirectory() as temporary:
            results_root = Path(temporary) / "results"
            dataset_dir = results_root / "fixture"
            dataset_dir.mkdir(parents=True)
            ablation_path = dataset_dir / "ablation.csv"
            ablation_path.write_text("default crop results", encoding="utf-8")

            with (
                patch("src.experiments.RESULTS_DIR", results_root),
                patch(
                    "src.experiments.extract_feature_table",
                    return_value=(features, labels, groups),
                ),
            ):
                run_resolution_study(
                    "fixture",
                    records=[],
                    resolutions=(32,),
                    n_jobs=1,
                )

            self.assertEqual(
                ablation_path.read_text(encoding="utf-8"),
                "default crop results",
            )


if __name__ == "__main__":
    unittest.main()
