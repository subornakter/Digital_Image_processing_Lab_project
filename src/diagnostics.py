"""Robustness and frequency-band checks for trained detector profiles."""

import json
import logging
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from config import DEFAULT_SENSITIVITY, RESULTS_DIR, RANDOM_SEED
from src.dataset import ImageRecord
from src.predict import _load_model_metadata, _resolve_threshold, _score_crop
from src.preprocessing import prepare_inference_image, read_rgb, reencode_rgb_as_jpeg

LOGGER = logging.getLogger(__name__)

ROBUSTNESS_CONDITIONS = (
    "clean",
    "jpeg_q90",
    "jpeg_q70",
    "jpeg_q50",
    "gaussian_blur",
    "resize_75_percent",
    "gaussian_noise",
)
FREQUENCY_CONDITIONS = (
    "clean",
    "fft_low_pass",
    "fft_high_pass",
    "fft_band_pass",
)


def _fft_band(image: np.ndarray, condition: str) -> np.ndarray:
    height, width = image.shape[:2]
    fy = np.fft.fftshift(np.fft.fftfreq(height))
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    radius = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    if condition == "fft_low_pass":
        mask = radius <= 0.15
    elif condition == "fft_high_pass":
        mask = radius >= 0.15
    else:
        mask = (radius >= 0.08) & (radius <= 0.3)
    output = []
    for channel in range(image.shape[2]):
        spectrum = np.fft.fftshift(np.fft.fft2(image[:, :, channel]))
        filtered = np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real
        if condition != "fft_low_pass":
            filtered += float(np.mean(image[:, :, channel]))
        output.append(filtered)
    return np.clip(np.stack(output, axis=2), 0, 255).astype(np.uint8)


def _transform(image: np.ndarray, condition: str, seed: int) -> np.ndarray:
    if condition == "clean":
        return image.copy()
    if condition.startswith("jpeg_q"):
        quality = int(condition.removeprefix("jpeg_q"))
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        success, encoded = cv2.imencode(
            ".jpg",
            bgr,
            [cv2.IMWRITE_JPEG_QUALITY, quality],
        )
        if not success:
            raise RuntimeError(f"Could not encode robustness sample at JPEG {quality}.")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError(f"Could not decode robustness sample at JPEG {quality}.")
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    if condition == "gaussian_blur":
        return cv2.GaussianBlur(image, (3, 3), sigmaX=0.8)
    if condition == "resize_75_percent":
        height, width = image.shape[:2]
        reduced = cv2.resize(
            image,
            (max(1, int(width * 0.75)), max(1, int(height * 0.75))),
            interpolation=cv2.INTER_AREA,
        )
        return cv2.resize(reduced, (width, height), interpolation=cv2.INTER_CUBIC)
    if condition == "gaussian_noise":
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 0.03 * 255.0, image.shape)
        return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if condition in FREQUENCY_CONDITIONS:
        return _fft_band(image, condition)
    raise ValueError(f"Unsupported robustness condition: {condition}.")


def _balanced_sample(
    records: Sequence[ImageRecord],
    sample_limit_per_class: int,
    seed: int,
) -> List[ImageRecord]:
    if sample_limit_per_class < 1:
        raise ValueError("sample_limit_per_class must be positive.")
    rng = np.random.default_rng(seed)
    selected = []
    for label in ("real", "fake"):
        candidates = [record for record in records if record.label == label]
        if not candidates:
            raise ValueError(f"No {label} records are available for diagnostics.")
        rng.shuffle(candidates)
        selected.extend(candidates[:sample_limit_per_class])
    return selected


def _metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> Dict[str, float]:
    y_true = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(scores, dtype=np.float64)
    predictions = probabilities >= threshold
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "fake_recall": float(recall_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "sample_count": int(y_true.size),
    }


def _write_failure_cases(
    dataset_id: str,
    cases: Sequence[Tuple[str, int, float, np.ndarray]],
) -> List[Dict[str, object]]:
    case_dir = RESULTS_DIR / dataset_id / "failure_cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    gallery = []
    counts = {"false_positive": 0, "false_negative": 0}
    for case_type, actual, probability, image in cases:
        if counts[case_type] >= 4:
            continue
        counts[case_type] += 1
        filename = f"{case_type}-{counts[case_type]}.jpg"
        interpolation = (
            cv2.INTER_AREA
            if max(image.shape[:2]) > 160
            else cv2.INTER_CUBIC
        )
        resized = cv2.resize(image, (160, 160), interpolation=interpolation)
        success = cv2.imwrite(
            str(case_dir / filename),
            cv2.cvtColor(resized, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )
        if not success:
            raise RuntimeError(f"Could not write failure-case thumbnail {filename}.")
        gallery.append(
            {
                "type": case_type,
                "actual": "fake" if actual else "real",
                "fake_probability": probability,
                "image": f"/results/{dataset_id}/failure_cases/{filename}",
            }
        )
    return gallery


def _internal_holdout_records(
    records: Sequence[ImageRecord],
    seed: int,
) -> List[ImageRecord]:
    labels = np.asarray([1 if record.label == "fake" else 0 for record in records])
    indices = np.arange(len(records))
    _, test_indices = train_test_split(
        indices,
        test_size=0.15,
        random_state=seed,
        stratify=labels,
    )
    return [records[int(index)] for index in test_indices]


def run_model_diagnostics(
    dataset_id: str,
    records: Sequence[ImageRecord],
    evaluation_protocol: str,
    sample_limit_per_class: int = 50,
    seed: int = RANDOM_SEED,
) -> Dict[str, object]:
    """Create corruption curves, FFT ablations, and benchmark failure thumbnails."""
    model, metadata = _load_model_metadata(dataset_id, None, None)
    crop_size = int(metadata["crop_size"])
    if evaluation_protocol == "internal_train_holdout":
        evaluation_records = _internal_holdout_records(records, seed)
    elif evaluation_protocol in {"official_test", "external_test"}:
        evaluation_records = list(records)
    else:
        raise ValueError(
            "evaluation_protocol must be internal_train_holdout, official_test, "
            "or external_test."
        )

    sample_records = _balanced_sample(
        evaluation_records,
        sample_limit_per_class,
        seed,
    )
    samples = []
    for record in sample_records:
        image = read_rgb(record.path)
        reencode_jpeg_quality = metadata.get("reencode_jpeg_quality")
        if image is not None and reencode_jpeg_quality is not None:
            image = reencode_rgb_as_jpeg(image, int(reencode_jpeg_quality))
        crop = (
            prepare_inference_image(image, dataset_id, crop_size)
            if image is not None
            else None
        )
        if crop is None:
            LOGGER.warning("Skipping unusable diagnostic sample: %s", record.path)
            continue
        samples.append((1 if record.label == "fake" else 0, crop))
    if not samples or {label for label, _ in samples} != {0, 1}:
        raise ValueError("Diagnostics need readable real and fake test images.")

    threshold = _resolve_threshold(metadata, DEFAULT_SENSITIVITY)
    labels = [label for label, _ in samples]
    scores_by_condition: Dict[str, List[float]] = {}
    robustness_rows = []
    frequency_rows = []
    failures = []
    for condition in dict.fromkeys(ROBUSTNESS_CONDITIONS + FREQUENCY_CONDITIONS):
        condition_scores = []
        for index, (label, crop) in enumerate(samples):
            transformed = _transform(crop, condition, seed + index)
            probability, _ = _score_crop(transformed, model, metadata)
            condition_scores.append(probability)
            if condition == "clean":
                predicted_fake = probability >= threshold
                if predicted_fake != bool(label):
                    failures.append(
                        (
                            "false_positive" if predicted_fake else "false_negative",
                            label,
                            probability,
                            crop,
                        )
                    )
        scores_by_condition[condition] = condition_scores
        if condition in ROBUSTNESS_CONDITIONS:
            robustness_rows.append(
                {
                    "condition": condition,
                    "sensitivity": DEFAULT_SENSITIVITY,
                    "threshold": threshold,
                    **_metrics(labels, condition_scores, threshold),
                }
            )
        if condition in FREQUENCY_CONDITIONS:
            frequency_rows.append(
                {
                    "condition": condition,
                    "sensitivity": DEFAULT_SENSITIVITY,
                    "threshold": threshold,
                    **_metrics(labels, condition_scores, threshold),
                }
            )

    gallery = _write_failure_cases(dataset_id, failures)
    result_dir = RESULTS_DIR / dataset_id
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(robustness_rows).to_csv(
        result_dir / "robustness.csv",
        index=False,
    )
    pd.DataFrame(frequency_rows).to_csv(
        result_dir / "frequency_ablation.csv",
        index=False,
    )
    summary: Dict[str, object] = {
        "dataset_id": dataset_id,
        "model": metadata.get("best_model", "unknown"),
        "model_type": metadata.get("model_type", "classical_ml"),
        "crop_size": crop_size,
        "evaluation_protocol": evaluation_protocol,
        "sample_count": len(samples),
        "threshold": threshold,
        "sensitivity": DEFAULT_SENSITIVITY,
        "robustness": robustness_rows,
        "frequency_ablation": frequency_rows,
        "failure_cases": gallery,
        "failure_case_note": (
            "Examples are benchmark errors; they do not establish why a prediction "
            "was wrong."
        ),
    }
    with (result_dir / "diagnostics.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
    return summary
