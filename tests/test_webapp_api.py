"""API tests for temporary uploads and in-memory DIP operations."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

import webapp.server as server
from webapp.server import app


class WebApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        success, encoded = cv2.imencode(
            ".png",
            np.full((96, 96, 3), 127, dtype=np.uint8),
        )
        if not success:
            raise RuntimeError("Could not encode the API fixture image.")
        cls.image_bytes = encoded.tobytes()

    def test_dip_lab_page_is_linked_in_navigation(self) -> None:
        response = self.client.get("/dip-lab")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Noise reduction (Non-local means)", response.text)
        self.assertIn("Wavelet decomposition", response.text)
        self.assertIn('href="/dip-lab"', response.text)

    def test_dip_lab_route_returns_processed_image_and_histograms(self) -> None:
        response = self.client.post(
            "/api/dip-lab",
            data={"operation": "histogram_equalization"},
            files={"image": ("fixture.png", self.image_bytes, "image/png")},
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(len(payload["histogram_before"]), 256)
        self.assertEqual(len(payload["histogram_after"]), 256)
        self.assertTrue(payload["image_png"])

    def test_dip_lab_route_accepts_noise_reduction_strength(self) -> None:
        response = self.client.post(
            "/api/dip-lab",
            data={"operation": "nlm_denoise", "denoise_strength": "12"},
            files={"image": ("fixture.png", self.image_bytes, "image/png")},
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["image_png"])

    def test_predict_upload_is_removed_after_request(self) -> None:
        observed_paths = []

        def fake_predict(
            image_path: Path,
            dataset_id: str,
            sensitivity: str,
            image_domain: str | None,
        ) -> dict[str, str]:
            self.assertTrue(image_path.is_file())
            self.assertEqual(dataset_id, "cifake")
            self.assertEqual(sensitivity, "balanced")
            self.assertIsNone(image_domain)
            observed_paths.append(image_path)
            return {"label": "REAL", "verdict": "Likely Real"}

        with patch("webapp.server.predict_image", side_effect=fake_predict):
            response = self.client.post(
                "/api/predict",
                data={"dataset_id": "cifake", "sensitivity": "balanced"},
                files={"image": ("fixture.png", self.image_bytes, "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["label"], "REAL")
        self.assertEqual(response.json()["verdict"], "Likely Real")
        self.assertEqual(response.json()["image_info"]["file_name"], "fixture.png")
        self.assertEqual(response.json()["image_info"]["size_bytes"], len(self.image_bytes))
        self.assertEqual(len(observed_paths), 1)
        self.assertFalse(observed_paths[0].exists())

    def test_predict_api_defaults_to_balanced_and_adds_report_fields(self) -> None:
        def fake_predict(
            image_path: Path,
            dataset_id: str,
            sensitivity: str,
            image_domain: str | None,
        ) -> dict[str, object]:
            self.assertEqual(sensitivity, "balanced")
            self.assertIsNone(image_domain)
            return {
                "label": "AI-GENERATED",
                "fake_probability": 0.8,
                "verdict": "Likely AI-Generated",
                "verdict_state": "likely_ai_generated",
            }

        with patch("webapp.server.predict_image", side_effect=fake_predict):
            response = self.client.post(
                "/api/predict",
                data={"dataset_id": "cifake"},
                files={"image": ("fixture.png", self.image_bytes, "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["label"], "AI-GENERATED")
        self.assertEqual(payload["verdict"], "Likely AI-Generated")
        self.assertEqual(payload["image_info"]["original_resolution"], {
            "width": 96,
            "height": 96,
        })

    def test_predict_api_preserves_model_input_and_group_permutation_fields(self) -> None:
        expected_region = {
            "mode": "center_crop",
            "description": "Center crop 32x32 of 96x96 image.",
            "model_input_size": {"width": 32, "height": 32},
            "crop_bounds": {"x": 32, "y": 32, "width": 32, "height": 32},
        }
        expected_scores = [{
            "group": "frequency",
            "score": 0.12,
            "method": "validation_group_permutation_roc_auc",
        }]
        expected_images = {"model_input": "cG5n"}

        with patch(
            "webapp.server.predict_image",
            return_value={
                "label": "REAL",
                "verdict": "Likely Real",
                "analysis_region": expected_region,
                "feature_group_scores": expected_scores,
                "images": expected_images,
            },
        ):
            response = self.client.post(
                "/api/predict",
                data={"dataset_id": "cifake"},
                files={"image": ("fixture.png", self.image_bytes, "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["analysis_region"], expected_region)
        self.assertEqual(payload["feature_group_scores"], expected_scores)
        self.assertEqual(payload["images"]["model_input"], "cG5n")

    def test_general_profile_is_not_reliable_until_audit_passes(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            models_dir = root / "models"
            results_dir = root / "results"
            general_model_dir = models_dir / "general"
            general_model_dir.mkdir(parents=True)
            (general_model_dir / "best_model.joblib").write_bytes(b"fixture")
            (general_model_dir / "metadata.json").write_text(
                '{"model_type":"classical_ml"}',
                encoding="utf-8",
            )
            with (
                patch.object(server, "MODELS_DIR", models_dir),
                patch.object(server, "RESULTS_DIR", results_dir),
            ):
                not_audited = {
                    item["id"]: item
                    for item in self.client.get("/api/datasets").json()["datasets"]
                }
                audit_path = results_dir / "general" / "audit_general.json"
                audit_path.parent.mkdir(parents=True)
                audit_path.write_text(
                    '{"status":"shortcut-affected"}',
                    encoding="utf-8",
                )
                shortcut_affected = {
                    item["id"]: item
                    for item in self.client.get("/api/datasets").json()["datasets"]
                }
                audit_path.write_text(
                    '{"status":"reliable"}',
                    encoding="utf-8",
                )
                audit_passed = {
                    item["id"]: item
                    for item in self.client.get("/api/datasets").json()["datasets"]
                }["general"]

        self.assertNotIn("general", not_audited)
        self.assertNotIn("general", shortcut_affected)
        self.assertEqual(audit_passed["availability"], "audit_passed")
        self.assertTrue(audit_passed["reliable"])
        self.assertTrue(audit_passed["trained"])

    def test_general_prediction_is_unavailable_until_audit_passes(self) -> None:
        with TemporaryDirectory() as temporary:
            results_dir = Path(temporary)
            audit_dir = results_dir / "general"
            audit_dir.mkdir()
            (audit_dir / "audit_general.json").write_text(
                '{"status":"shortcut-affected"}',
                encoding="utf-8",
            )
            with patch.object(server, "RESULTS_DIR", results_dir):
                response = self.client.post(
                    "/api/predict",
                    data={"dataset_id": "general"},
                    files={"image": ("fixture.png", self.image_bytes, "image/png")},
                )
                heatmap_response = self.client.post(
                    "/api/patch-heatmap",
                    data={"dataset_id": "general"},
                    files={"image": ("fixture.png", self.image_bytes, "image/png")},
                )

        self.assertEqual(response.status_code, 503)
        self.assertIn("shortcut audit has not passed", response.json()["detail"])
        self.assertEqual(heatmap_response.status_code, 503)

    def test_datasets_api_reports_clickable_untrained_profiles_and_commands(self) -> None:
        with TemporaryDirectory() as temporary:
            models_dir = Path(temporary)
            cifake_dir = models_dir / "cifake"
            cifake_dir.mkdir()
            (cifake_dir / "metadata.json").write_text(
                '{"model_type":"classical_ml"}',
                encoding="utf-8",
            )
            (cifake_dir / "best_model.joblib").write_bytes(b"fixture")

            with patch.object(server, "MODELS_DIR", models_dir):
                response = self.client.get("/api/datasets")
                page = self.client.get("/detector")

        self.assertEqual(response.status_code, 200)
        profiles = {item["id"]: item for item in response.json()["datasets"]}
        self.assertTrue(profiles["cifake"]["trained"])
        self.assertEqual(profiles["cifake"]["availability"], "ready")
        self.assertFalse(profiles["biggan"]["trained"])
        self.assertEqual(profiles["biggan"]["availability"], "not_trained")
        self.assertEqual(
            profiles["biggan"]["training_command"],
            "python main.py train --dataset biggan",
        )
        self.assertEqual(
            profiles["cifake"]["display_name"],
            "CIFAKE - small objects (32x32)",
        )
        cifake_option = page.text.split('<option value="cifake"', 1)[1].split(
            "</option>", 1
        )[0]
        self.assertNotIn("disabled", cifake_option)
        self.assertIn("Faces (256x256)", page.text)
        self.assertIn("BigGAN / ImageNet-style objects (128x128)", page.text)

    def test_patch_heatmap_route_decodes_rgb_and_returns_scores(self) -> None:
        expected = {
            "grid_size": {"columns": 1, "rows": 1},
            "patches": [{"fake_probability": 0.75}],
        }
        with patch("webapp.server.patch_heatmap", return_value=expected) as analyze:
            response = self.client.post(
                "/api/patch-heatmap",
                data={"dataset_id": "cifake"},
                files={"image": ("fixture.png", self.image_bytes, "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        passed_image = analyze.call_args.args[0]
        self.assertEqual(passed_image.shape, (96, 96, 3))


if __name__ == "__main__":
    unittest.main()
