"""Focused tests for calibrated inference and its diagnostic response."""

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import joblib
import numpy as np
import pandas as pd
import torch

import src.predict as predictor
from src.features.extractor import extract_all_features, extract_feature_groups
from src.models import create_model_pipeline


class PredictionTests(unittest.TestCase):
    """Verify model loading, probabilities, visuals, and no-upscale validation."""

    def test_general_model_performance_uses_internal_holdout_metrics(self) -> None:
        with TemporaryDirectory() as temporary:
            metrics_dir = Path(temporary) / "general"
            metrics_dir.mkdir()
            (metrics_dir / "metrics.json").write_text(
                json.dumps(
                    {
                        "protocol": "internal holdout",
                        "internal_holdout": {
                            "accuracy": 0.72,
                            "recall": 0.81,
                        },
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(predictor, "RESULTS_DIR", Path(temporary)):
                performance = predictor._model_performance("general")

        self.assertEqual(performance["accuracy"], 0.72)
        self.assertEqual(performance["fake_recall"], 0.81)
        self.assertEqual(
            performance["protocol_label"],
            "internal holdout from train records",
        )

    def test_shortcut_affected_general_prediction_is_inconclusive(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            results_dir = root / "results"
            audit_dir = results_dir / "general"
            audit_dir.mkdir(parents=True)
            (audit_dir / "audit_general.json").write_text(
                json.dumps(
                    {
                        "status": "shortcut-affected",
                        "audit_passed": False,
                    }
                ),
                encoding="utf-8",
            )
            image_path = root / "real.png"
            self.assertTrue(
                cv2.imwrite(
                    str(image_path),
                    np.full((128, 128, 3), 120, dtype=np.uint8),
                )
            )
            metadata = {
                "crop_size": 128,
                "reencode_jpeg_quality": 90,
                "thresholds": {"balanced": 0.436, "high_recall": 0.025},
                "feature_groups": {},
            }
            patch_analysis = {
                "patches": [{"fake_probability": 0.977}],
                "mean_fake_probability": 0.977,
                "std_fake_probability": 0.0,
                "patch_count": 1,
                "ai_vote_count": 1,
                "histogram": [],
            }
            with (
                patch.object(predictor, "RESULTS_DIR", results_dir),
                patch.object(predictor, "_load_model_metadata", return_value=(object(), metadata)),
                patch.object(predictor, "_score_crop", return_value=(0.977, {})),
                patch.object(predictor, "_score_patch_views", return_value=patch_analysis),
                patch.object(
                    predictor,
                    "_diagnostic_images",
                    return_value=({}, np.asarray([]), {}, False),
                ),
                patch.object(
                    predictor,
                    "_jpeg_quality_estimate",
                    return_value=("png", None),
                ),
                patch.object(predictor, "_model_performance", return_value={}),
            ):
                result = predictor.predict_image(image_path, "general")

        self.assertEqual(result["fake_probability"], 0.977)
        self.assertEqual(result["score_interpretation"], "unvalidated_model_score")
        self.assertEqual(result["verdict"], "Inconclusive")
        self.assertEqual(result["verdict_state"], "inconclusive")
        self.assertEqual(result["label"], "INCONCLUSIVE")
        self.assertTrue(result["verdict_guardrail"]["force_inconclusive"])
        self.assertEqual(result["reliability"]["level"], "Low")
        self.assertEqual(
            result["reliability"]["warnings"][0]["code"],
            "profile_shortcut_audit_failed",
        )

    def test_prediction_includes_diagnostics_and_rejects_small_images(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_dir = root / "models" / "fixture"
            model_dir.mkdir(parents=True)
            rows = []
            labels = []
            first_image = None
            rng = np.random.default_rng(42)
            for label, base in (("real", 45), ("fake", 205)):
                for index in range(5):
                    image = np.clip(
                        rng.normal(base, 20, (32, 32, 3)),
                        0,
                        255,
                    ).astype(np.uint8)
                    if first_image is None:
                        first_image = image
                    rows.append(extract_all_features(image))
                    labels.append(0 if label == "real" else 1)

            assert first_image is not None
            features = pd.DataFrame(rows)
            model = create_model_pipeline(
                "random_forest",
                parameters={"n_estimators": 10},
            )
            model.fit(features, np.asarray(labels))
            joblib.dump(model, model_dir / "best_model.joblib")
            feature_groups = extract_feature_groups(first_image)
            metadata = {
                "model_type": "classical_ml",
                "crop_size": 32,
                "feature_columns": list(features.columns),
                "feature_groups": {
                    group: list(values) for group, values in feature_groups.items()
                },
                "best_model": "random_forest",
                "feature_baseline": features.median().to_dict(),
                "feature_group_permutation_importance": [
                    {
                        "group": "frequency",
                        "score": 0.12,
                        "score_std": 0.02,
                        "method": "validation_group_permutation_roc_auc",
                        "repeats": 5,
                    }
                ],
            }
            (model_dir / "metadata.json").write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )

            large_path = root / "large.png"
            self.assertTrue(
                cv2.imwrite(
                    str(large_path),
                    np.full((64, 64, 3), 120, dtype=np.uint8),
                )
            )
            with patch.object(predictor, "MODELS_DIR", root / "models"):
                result = predictor.predict_image(large_path, "fixture")
                self.assertIsNotNone(result["resolution_warning"])
                self.assertIn(result["label"], ("REAL", "AI-GENERATED"))
                self.assertEqual(result["decision_threshold"], 0.5)
                self.assertIn(
                    result["verdict"],
                    ("Likely Real", "Inconclusive", "Likely AI-Generated"),
                )
                self.assertEqual(result["sensitivity"], "balanced")
                self.assertEqual(result["inconclusive_margin"], 0.1)
                self.assertIn("feature_group_scores", result)
                self.assertTrue(result["feature_group_scores"])
                self.assertEqual(
                    result["feature_group_scores"][0]["method"],
                    "validation_group_permutation_roc_auc",
                )
                self.assertEqual(
                    result["analysis_region"]["crop_bounds"],
                    {"x": 16, "y": 16, "width": 32, "height": 32},
                )
                self.assertEqual(result["patch_analysis"]["patch_count"], 9)
                self.assertIn("model_performance", result)
                model_input = cv2.imdecode(
                    np.frombuffer(
                        base64.b64decode(result["images"]["model_input"]),
                        dtype=np.uint8,
                    ),
                    cv2.IMREAD_COLOR,
                )
                self.assertEqual(model_input.shape[:2], (32, 32))

                heatmap = predictor.patch_heatmap(
                    np.full((64, 64, 3), 120, dtype=np.uint8),
                    "fixture",
                )
                self.assertEqual(heatmap["grid_size"], {"columns": 3, "rows": 3})
                self.assertEqual(len(heatmap["patches"]), 9)

                metadata["reencode_jpeg_quality"] = 90
                (model_dir / "metadata.json").write_text(
                    json.dumps(metadata),
                    encoding="utf-8",
                )
                with patch.object(
                    predictor,
                    "reencode_rgb_as_jpeg",
                    wraps=predictor.reencode_rgb_as_jpeg,
                ) as reencode:
                    predictor.predict_image(large_path, "fixture")
                    predictor.patch_heatmap(
                        np.full((64, 64, 3), 120, dtype=np.uint8),
                        "fixture",
                    )
                self.assertEqual(reencode.call_count, 2)
                self.assertTrue(
                    all(call.args[1] == 90 for call in reencode.call_args_list)
                )

                metadata["thresholds"] = {
                    "high_recall": 0.1,
                    "balanced": 0.9,
                }
                (model_dir / "metadata.json").write_text(
                    json.dumps(metadata),
                    encoding="utf-8",
                )
                balanced_result = predictor.predict_image(
                    large_path,
                    "fixture",
                    sensitivity="balanced",
                )
                self.assertEqual(balanced_result["decision_threshold"], 0.9)

                metadata["decision_threshold"] = 0.0
                metadata.pop("thresholds")
                (model_dir / "metadata.json").write_text(
                    json.dumps(metadata),
                    encoding="utf-8",
                )
                sensitive_result = predictor.predict_image(large_path, "fixture")
                self.assertEqual(sensitive_result["label"], "AI-GENERATED")
                self.assertEqual(sensitive_result["decision_threshold"], 0.0)

                for encoded_image in result["images"].values():
                    self.assertTrue(
                        base64.b64decode(encoded_image).startswith(b"\x89PNG")
                    )

                small_path = root / "small.png"
                self.assertTrue(
                    cv2.imwrite(
                        str(small_path),
                        np.full((16, 16, 3), 120, dtype=np.uint8),
                    )
                )
                with self.assertRaisesRegex(ValueError, "Upscaling is disabled"):
                    predictor.predict_image(small_path, "fixture")

    def test_prediction_loads_cifake_cnn_metadata(self) -> None:
        from src.deep_learning import CIFakeCNN

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_dir = root / "models" / "cifake"
            model_dir.mkdir(parents=True)
            model_path = model_dir / "cifake_cnn.pt"
            torch.save(CIFakeCNN().state_dict(), model_path)

            sample = np.full((64, 64, 3), 120, dtype=np.uint8)
            feature_groups = extract_feature_groups(sample)
            metadata = {
                "model_type": "pytorch_cnn",
                "model_path": str(model_path),
                "crop_size": 32,
                "feature_columns": list(extract_all_features(sample)),
                "feature_groups": {
                    group: list(values) for group, values in feature_groups.items()
                },
                "best_model": "CIFAKE CNN",
            }
            metadata_path = model_dir / "deep_learning_metadata.json"
            metadata_path.write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )
            image_path = root / "image.png"
            self.assertTrue(cv2.imwrite(str(image_path), sample))

            with patch.object(predictor, "MODELS_DIR", root / "models"):
                result = predictor.predict_image(
                    image_path,
                    "cifake",
                    metadata_path=metadata_path,
                )

        self.assertEqual(result["model"], "CIFAKE CNN")
        self.assertGreaterEqual(result["fake_probability"], 0.0)
        self.assertLessEqual(result["fake_probability"], 1.0)
        self.assertEqual(result["model_crop_size"], 32)
        self.assertEqual(result["input_method"], "CNN RGB pixels")
        self.assertEqual(result["feature_summary"], {})
        self.assertEqual(
            result["analysis_region"]["mode"],
            "whole_image_area_downscale",
        )
        self.assertEqual(
            result["analysis_region"]["description"],
            "Whole image area-downscaled to 32x32 from 64x64.",
        )
        self.assertIsNone(result["analysis_region"]["crop_bounds"])
        model_input = cv2.imdecode(
            np.frombuffer(
                base64.b64decode(result["images"]["model_input"]),
                dtype=np.uint8,
            ),
            cv2.IMREAD_COLOR,
        )
        self.assertEqual(model_input.shape[:2], (32, 32))
        self.assertEqual(result["patch_analysis"]["patch_count"], 1)

    def test_legacy_cifake_cnn_metadata_cannot_become_active_model(self) -> None:
        with TemporaryDirectory() as temporary:
            model_dir = Path(temporary) / "models" / "cifake"
            model_dir.mkdir(parents=True)
            metadata = {
                "model_type": "pytorch_cnn",
                "crop_size": 32,
                "feature_columns": [],
                "feature_groups": {},
            }
            (model_dir / "metadata.json").write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )
            with patch.object(predictor, "MODELS_DIR", Path(temporary) / "models"):
                with self.assertRaisesRegex(FileNotFoundError, "classical DIP model"):
                    predictor._load_model_metadata("cifake", None, None)

    def test_inconclusive_band_is_centered_on_selected_threshold(self) -> None:
        self.assertEqual(
            predictor._verdict_for_probability(0.39, 0.5, 0.1),
            ("likely_real", "Likely Real"),
        )
        self.assertEqual(
            predictor._verdict_for_probability(0.45, 0.5, 0.1),
            ("inconclusive", "Inconclusive"),
        )
        self.assertEqual(
            predictor._verdict_for_probability(0.61, 0.5, 0.1),
            ("likely_ai_generated", "Likely AI-Generated"),
        )


if __name__ == "__main__":
    unittest.main()
