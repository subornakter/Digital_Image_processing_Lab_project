"""Generator-held-out experiments for the general profile."""

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from config import GENERAL_GENERATORS, MODELS_DIR, RESULTS_DIR
from src.dataset import ImageRecord
from src.experiments import extract_feature_table
from src.models import (
    calibrate_probability_model,
    create_model_pipeline,
    encode_labels,
    positive_class_scores,
    select_recall_threshold,
)
from src.evaluate import evaluate_classifier

GENERAL_MODEL_NAME = "svm"
GENERAL_MODEL_PARAMETERS = {"C": 1.0, "gamma": "scale"}
GENERAL_FEATURE_GROUPS = ("texture", "edge")


def _select_general_features(
    features: pd.DataFrame,
    groups: Dict[str, list[str]],
) -> pd.DataFrame:
    """Keep the groups that performed best on generator-held-out comparisons."""
    missing_groups = [name for name in GENERAL_FEATURE_GROUPS if name not in groups]
    if missing_groups:
        raise ValueError(f"General feature groups are missing: {missing_groups}")

    selected_columns = {
        column
        for group in GENERAL_FEATURE_GROUPS
        for column in groups[group]
    }
    columns = [column for column in features.columns if column in selected_columns]
    if len(columns) != len(selected_columns):
        raise ValueError("Selected General feature groups do not match the feature table.")
    if not columns:
        raise ValueError("Selected General feature groups contain no features.")
    return features.loc[:, columns]


def _create_general_estimator() -> object:
    """Create the calibrated SVM selected for General generator holdouts."""
    return calibrate_probability_model(
        create_model_pipeline(
            GENERAL_MODEL_NAME,
            random_state=42,
            parameters=GENERAL_MODEL_PARAMETERS,
        ),
        GENERAL_MODEL_NAME,
    )


def _add_false_positive_rate(metrics: Dict[str, object]) -> None:
    """Add real-image false-positive rate from the standard confusion matrix."""
    matrix = np.asarray(metrics.get("confusion_matrix"), dtype=np.float64)
    if matrix.shape != (2, 2) or matrix[0].sum() <= 0:
        raise ValueError("Binary evaluation metrics must include a 2x2 confusion matrix.")
    metrics["false_positive_rate"] = float(matrix[0, 1] / matrix[0].sum())


def _select_balanced_threshold(
    labels: Iterable[object],
    fake_scores: Iterable[float],
) -> float:
    """Choose the most balanced-accuracy operating point, preferring fewer FPs."""
    encoded_labels = encode_labels(labels)
    scores = np.asarray(list(fake_scores), dtype=np.float64)
    if scores.ndim != 1 or scores.size != encoded_labels.size:
        raise ValueError("Fake scores and labels must have equal one-dimensional lengths.")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Fake scores must be finite probabilities between 0 and 1.")

    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        encoded_labels,
        scores,
    )
    finite_indices = np.flatnonzero(np.isfinite(thresholds))
    balanced_accuracy = (
        true_positive_rate[finite_indices]
        + 1.0
        - false_positive_rate[finite_indices]
    ) / 2.0
    best_accuracy = float(np.max(balanced_accuracy))
    best_indices = finite_indices[
        np.isclose(balanced_accuracy, best_accuracy, rtol=0.0, atol=1e-12)
    ]
    return float(np.max(thresholds[best_indices]))


def _generator_holdout_indices(
    labels: Sequence[str],
    records: Sequence[ImageRecord],
    held_out_generator: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint train/test indices for one generator and matched real set."""
    if len(labels) != len(records):
        raise ValueError("Labels and source records must have equal lengths.")
    held_out_fake = np.asarray(
        [
            index
            for index, record in enumerate(records)
            if labels[index] == "fake" and record.generator == held_out_generator
        ],
        dtype=np.int64,
    )
    if held_out_fake.size == 0:
        raise ValueError(f"No fake records found for generator {held_out_generator!r}.")
    real_indices = np.flatnonzero(np.asarray(labels) == "real")
    if real_indices.size < held_out_fake.size:
        raise ValueError(
            "Not enough real records to match the held-out generator sample."
        )
    test_indices = np.concatenate(
        (held_out_fake, real_indices[: held_out_fake.size])
    )
    train_indices = np.setdiff1d(
        np.arange(len(records), dtype=np.int64),
        test_indices,
        assume_unique=True,
    )
    return train_indices, test_indices


def _stratified_train_validation_split(
    features: pd.DataFrame,
    labels: Iterable[object],
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Return a label-encoded, stratified training/validation split."""
    encoded_labels = encode_labels(labels)
    if len(features) != len(encoded_labels):
        raise ValueError("Feature rows and labels must have equal lengths.")
    indices = np.arange(len(features))
    train_indices, validation_indices = train_test_split(
        indices,
        test_size=0.25,
        random_state=seed,
        stratify=encoded_labels,
    )
    return (
        features.iloc[train_indices],
        encoded_labels[train_indices],
        features.iloc[validation_indices],
        encoded_labels[validation_indices],
    )


def _generators(records: Sequence[ImageRecord]) -> list[str]:
    found = sorted(
        {
            record.generator
            for record in records
            if record.label == "fake"
            and record.generator
            and record.generator.strip().lower() not in {"ms_coco", "unknown"}
        }
    )
    return found


def _train_serving_model(
    records: Sequence[ImageRecord],
    all_features: pd.DataFrame,
    all_labels: np.ndarray,
    groups: Dict[str, list[str]],
    crop_size: int,
    jpeg_quality: int,
    held_out_generator: Optional[str],
) -> Dict[str, object]:
    """Train and persist the general model with labelled internal metrics."""
    active_groups = {
        name: list(groups[name])
        for name in GENERAL_FEATURE_GROUPS
    }
    training_records = [
        index
        for index, record in enumerate(records)
        if not (
            held_out_generator is not None
            and record.label == "fake"
            and record.generator == held_out_generator
        )
    ]
    features = all_features.iloc[training_records]
    labels = all_labels[training_records]
    fit_x, fit_y, validation_x, validation_y = (
        _stratified_train_validation_split(features, labels)
    )
    threshold_model = _create_general_estimator()
    threshold_model.fit(fit_x, fit_y)
    validation_scores = positive_class_scores(threshold_model, validation_x)
    balanced_threshold = _select_balanced_threshold(
        validation_y,
        validation_scores,
    )
    high_recall_threshold = select_recall_threshold(
        validation_y,
        validation_scores,
        target_recall=0.99,
    )
    internal_metrics = evaluate_classifier(
        threshold_model,
        validation_x,
        validation_y,
        decision_threshold=balanced_threshold,
    )
    _add_false_positive_rate(internal_metrics)
    internal_metrics["protocol"] = "internal holdout"

    final_model = _create_general_estimator()
    encoded_labels = encode_labels(labels)
    final_model.fit(features, encoded_labels)

    model_dir = MODELS_DIR / "general"
    result_dir = RESULTS_DIR / "general"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "best_model.joblib"
    joblib.dump(final_model, model_path, compress=3)
    metadata = {
        "dataset_id": "general",
        "model_type": "classical_ml",
        "crop_size": crop_size,
        "reencode_jpeg_quality": jpeg_quality,
        "feature_columns": list(features.columns),
        "feature_groups": active_groups,
        "active_feature_groups": list(GENERAL_FEATURE_GROUPS),
        "model_parameters": GENERAL_MODEL_PARAMETERS,
        "label_mapping": {"real": 0, "fake": 1},
        "best_model": GENERAL_MODEL_NAME,
        "decision_threshold": balanced_threshold,
        "thresholds": {
            "balanced": balanced_threshold,
            "high_recall": high_recall_threshold,
        },
        "threshold_objectives": {
            "balanced": "maximum validation balanced accuracy (Youden J)",
            "high_recall": "minimum threshold achieving 99% validation fake recall",
        },
        "default_sensitivity": "balanced",
        "training_split": (
            "all general training records except held-out generator"
            if held_out_generator
            else "all general training records"
        ),
        "evaluation_split": "internal holdout",
        "held_out_generator": held_out_generator,
        "model_path": str(model_path.resolve()),
        "feature_baseline": {
            str(name): float(value)
            for name, value in features.median().items()
        },
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    metrics = {
        "dataset_id": "general",
        "model_type": "classical_ml",
        "best_model": GENERAL_MODEL_NAME,
        "active_feature_groups": list(GENERAL_FEATURE_GROUPS),
        "model_parameters": GENERAL_MODEL_PARAMETERS,
        "crop_size": crop_size,
        "reencode_jpeg_quality": jpeg_quality,
        "sample_count": len(features),
        "internal_holdout": internal_metrics,
        "protocol": "internal holdout",
        "threshold_objectives": {
            "balanced": "maximum validation balanced accuracy (Youden J)",
            "high_recall": "minimum threshold achieving 99% validation fake recall",
        },
        "held_out_generator": held_out_generator,
        "model_path": str(model_path.resolve()),
    }
    (result_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return metrics


def run_general_generator_evaluation(
    records: Sequence[ImageRecord],
    crop_size: int = 128,
    jpeg_quality: int = 90,
    holdout_generator: Optional[str] = None,
    leave_one_out: bool = True,
    n_jobs: int = -1,
) -> Dict[str, object]:
    """Train on other generators and test on each held-out generator."""
    generators = _generators(records)
    selected = (
        [holdout_generator]
        if holdout_generator is not None
        else (
            generators
            if leave_one_out
            else []
        )
    )
    if holdout_generator is not None and holdout_generator not in generators:
        raise ValueError(
            f"Unknown held-out generator {holdout_generator!r}; "
            f"available: {', '.join(generators)}"
        )

    result_root = RESULTS_DIR / "general"
    result_root.mkdir(parents=True, exist_ok=True)
    loo_rows = []
    single_metrics = None
    all_features, all_labels, groups, usable_records = extract_feature_table(
        "general",
        records,
        crop_size,
        n_jobs=n_jobs,
        reencode_jpeg_quality=jpeg_quality,
        return_records=True,
    )
    if len(usable_records) != len(all_features):
        raise RuntimeError(
            "The cached general feature table is not aligned with its source records."
        )
    groups = {
        name: list(groups[name])
        for name in GENERAL_FEATURE_GROUPS
        if name in groups
    }
    all_features = _select_general_features(all_features, groups)
    for held_out in selected:
        train_indices, test_indices = _generator_holdout_indices(
            all_labels,
            usable_records,
            held_out,
        )
        train_features = all_features.iloc[train_indices]
        train_labels = all_labels[train_indices]
        test_features = all_features.iloc[test_indices]
        test_labels = all_labels[test_indices]

        (
            fit_features,
            fit_labels,
            validation_features,
            validation_labels,
        ) = _stratified_train_validation_split(
            train_features,
            train_labels,
        )
        estimator = _create_general_estimator()
        estimator.fit(fit_features, fit_labels)
        validation_scores = positive_class_scores(estimator, validation_features)
        threshold = _select_balanced_threshold(
            encode_labels(validation_labels),
            validation_scores,
        )
        metrics = evaluate_classifier(
            estimator,
            test_features,
            encode_labels(test_labels),
            decision_threshold=threshold,
        )
        _add_false_positive_rate(metrics)
        metrics["protocol"] = "held-out generator"
        metrics["held_out_generator"] = held_out
        loo_rows.append(
            {
                "held_out_generator": held_out,
                "accuracy": metrics["accuracy"],
                "real_false_positive_rate": metrics["false_positive_rate"],
                "fake_recall": metrics["recall"],
                "roc_auc": metrics["roc_auc"],
                "sample_count": metrics["sample_count"],
                "protocol": "held-out generator",
            }
        )
        if held_out == holdout_generator:
            single_metrics = metrics

    internal_metrics = _train_serving_model(
        usable_records,
        all_features,
        all_labels,
        groups,
        crop_size,
        jpeg_quality,
        holdout_generator,
    )

    loo_path = result_root / "leave_one_generator_out.csv"
    fieldnames = [
        "held_out_generator",
        "accuracy",
        "real_false_positive_rate",
        "fake_recall",
        "roc_auc",
        "sample_count",
        "protocol",
    ]
    with loo_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(loo_rows)

    report = {
        "dataset_id": "general",
        "protocol": (
            "held-out generator"
            if holdout_generator is not None
            else "leave-one-generator-out"
            if selected
            else "internal holdout"
        ),
        "holdout_generator": holdout_generator,
        "crop_size": crop_size,
        "reencode_jpeg_quality": jpeg_quality,
        "generators": generators,
        "leave_one_generator_out": loo_rows,
        "leave_one_generator_out_note": (
            (
                "These folds were used during candidate selection; results are "
                "diagnostic rather than independent confirmation."
            )
            if selected
            else (
                "No per-generator labels were available, so only the internal "
                "holdout protocol was evaluated."
            )
        ),
        "leave_one_generator_out_path": str(loo_path.resolve()),
        "held_out_generator_metrics": single_metrics,
        "internal_holdout_metrics": internal_metrics["internal_holdout"],
        "model_path": internal_metrics["model_path"],
    }
    variant = f"general_{holdout_generator or 'loo'}_jpeg{jpeg_quality}"
    metrics_path = result_root / f"metrics_{variant}.json"
    metrics_path.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return report
