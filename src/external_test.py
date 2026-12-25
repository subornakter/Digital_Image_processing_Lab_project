"""Evaluate saved profiles on a user-supplied external image collection."""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score

from config import DATASETS, IMAGE_EXTENSIONS, RESULTS_DIR
from src.predict import (
    _load_model_metadata,
    _resolve_threshold,
    _score_crop,
)
from src.preprocessing import prepare_inference_image, read_rgb, reencode_rgb_as_jpeg


def _external_records(directory: Path) -> List[Tuple[Path, int]]:
    """Discover labeled files in the required real/ and ai/ subfolders."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"External-test directory does not exist: {root}")
    records = []
    for folder, label in (("real", 0), ("ai", 1)):
        class_dir = root / folder
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"External-test class directory is missing: {class_dir}"
            )
        records.extend(
            (path, label)
            for path in sorted(class_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    labels = {label for _, label in records}
    if not records or labels != {0, 1}:
        raise ValueError(
            "External-test data must contain at least one supported image in "
            "both real/ and ai/."
        )
    return records


def _write_failure_thumbnail(
    image_path: Path,
    destination: Path,
    expected: int,
    predicted: int,
) -> None:
    """Save a small labeled copy of one external-test error."""
    image = read_rgb(image_path)
    if image is None:
        raise ValueError(f"Could not decode failure-gallery image: {image_path}")
    height, width = image.shape[:2]
    scale = min(1.0, 320 / max(height, width))
    thumbnail = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    display = cv2.cvtColor(thumbnail, cv2.COLOR_RGB2BGR)
    expected_text = "expected AI" if expected else "expected real"
    predicted_text = "predicted AI" if predicted else "predicted real"
    cv2.putText(
        display,
        f"{expected_text}; {predicted_text}",
        (7, max(18, display.shape[0] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(destination), display):
        raise RuntimeError(f"Could not write failure-gallery image: {destination}")


def run_external_test(
    directory: Path,
    sensitivity: str = "balanced",
) -> Dict[str, object]:
    """Evaluate every registered saved model and save its failure gallery."""
    if sensitivity not in {"balanced", "high_recall"}:
        raise ValueError("Sensitivity must be 'balanced' or 'high_recall'.")
    records = _external_records(Path(directory))
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir = RESULTS_DIR / "external_test" / Path(directory).name / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    labels = np.asarray([label for _, label in records], dtype=np.int64)
    profile_results: Dict[str, object] = {}

    for dataset_id in DATASETS:
        model, metadata = _load_model_metadata(
            dataset_id,
            model_path=None,
            metadata_path=None,
        )
        threshold = _resolve_threshold(metadata, sensitivity)
        crop_size = int(metadata["crop_size"])
        failures = []
        predictions = []
        gallery_dir = run_dir / dataset_id / "failure_gallery"
        gallery_dir.mkdir(parents=True, exist_ok=True)

        for index, (image_path, expected) in enumerate(records):
            image = read_rgb(image_path)
            if image is None:
                raise ValueError(f"Could not decode external-test image: {image_path}")
            quality = metadata.get("reencode_jpeg_quality")
            if quality is not None:
                image = reencode_rgb_as_jpeg(image, int(quality))
            model_input = prepare_inference_image(image, dataset_id, crop_size)
            if model_input is None:
                raise ValueError(
                    f"{image_path} is smaller than the {crop_size}px "
                    f"'{dataset_id}' model input."
                )
            probability, _ = _score_crop(model_input, model, metadata)
            predicted = int(probability >= threshold)
            predictions.append(predicted)
            if predicted != expected:
                filename = (
                    f"{index:05d}_expected-{'ai' if expected else 'real'}"
                    f"_predicted-{'ai' if predicted else 'real'}.jpg"
                )
                output_path = gallery_dir / filename
                _write_failure_thumbnail(
                    image_path,
                    output_path,
                    expected,
                    predicted,
                )
                failures.append(
                    {
                        "file_name": image_path.name,
                        "expected_class": "ai" if expected else "real",
                        "predicted_class": "ai" if predicted else "real",
                        "fake_probability": float(probability),
                        "thumbnail": str(output_path),
                    }
                )

        matrix = confusion_matrix(labels, predictions, labels=[0, 1])
        profile_results[dataset_id] = {
            "model": metadata.get("best_model", "unknown"),
            "sensitivity": sensitivity,
            "decision_threshold": threshold,
            "sample_count": int(len(labels)),
            "accuracy": float(accuracy_score(labels, predictions)),
            "fake_recall": float(
                recall_score(labels, predictions, pos_label=1, zero_division=0)
            ),
            "confusion_matrix": matrix.tolist(),
            "confusion_matrix_labels": ["real", "ai"],
            "protocol_label": (
                "small external set, user-supplied; intended for unseen "
                "generators (not independently verified)"
            ),
            "failure_count": len(failures),
            "failure_gallery": failures,
            "failure_gallery_dir": str(gallery_dir),
        }

    report: Dict[str, object] = {
        "external_directory": str(Path(directory).resolve()),
        "sample_count": len(records),
        "sensitivity": sensitivity,
        "protocol_label": (
            "small external set, user-supplied; intended for unseen generators "
            "(not independently verified)"
        ),
        "profiles": profile_results,
    }
    report_path = run_dir / "report.json"
    report["report_path"] = str(report_path)
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    return report
