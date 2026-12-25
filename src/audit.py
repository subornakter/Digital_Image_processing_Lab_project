"""Dataset metadata audit and non-content shortcut baseline."""

import json
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import RANDOM_SEED, RESULTS_DIR
from src.dataset import ImageRecord
from src.preprocessing import preprocess_biggan_image

LOGGER = logging.getLogger(__name__)

SHORTCUT_WARNING_THRESHOLD = 0.60
PROCESSED_SHORTCUT_WARNING_THRESHOLD = 0.65
NUMERIC_CONFOUNDERS = (
    "width",
    "height",
    "file_size_bytes",
    "jpeg_quality_estimate",
)

_LUMA_QUANTIZATION = (
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
)
_CHROMA_QUANTIZATION = (
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
)


def _estimate_quality_from_tables(
    quantization: Optional[Dict[int, Sequence[int]]],
) -> Optional[int]:
    """Estimate conventional JPEG quality by matching standard quantization tables."""
    if not quantization:
        return None

    tables = []
    for table_id, values in quantization.items():
        if len(values) != 64:
            continue
        base = _LUMA_QUANTIZATION if table_id == 0 else _CHROMA_QUANTIZATION
        tables.append((base, np.asarray(values, dtype=np.float64)))
    if not tables:
        return None

    best_quality: Optional[int] = None
    best_error = float("inf")
    for quality in range(1, 101):
        scale = 5000 / quality if quality < 50 else 200 - 2 * quality
        errors = []
        for base, actual in tables:
            expected = np.clip(
                np.floor((np.asarray(base, dtype=np.float64) * scale + 50) / 100),
                1,
                255,
            )
            errors.append(float(np.mean(np.abs(actual - expected))))
        error = float(np.mean(errors))
        if error < best_error:
            best_quality = quality
            best_error = error
    return best_quality


def _image_metadata(path: Path) -> Dict[str, object]:
    """Read source container, dimensions, byte size, and estimated JPEG quality."""
    with Image.open(path) as image:
        image_format = (image.format or path.suffix.lstrip(".")).lower()
        width, height = image.size
        quality = (
            _estimate_quality_from_tables(getattr(image, "quantization", None))
            if image_format in {"jpeg", "jpg"}
            else None
        )
    return {
        "format": image_format,
        "width": int(width),
        "height": int(height),
        "file_size_bytes": path.stat().st_size,
        "jpeg_quality_estimate": quality,
    }


def _numeric_summary(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    summary: Dict[str, object] = {}
    for name in NUMERIC_CONFOUNDERS:
        values = [
            float(row[name])
            for row in rows
            if row[name] is not None
        ]
        summary[name] = {
            "count": len(values),
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values)) if values else None,
            "min": float(np.min(values)) if values else None,
            "median": float(np.median(values)) if values else None,
            "max": float(np.max(values)) if values else None,
        }
    return summary


def _class_summary(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    formats = Counter(str(row["format"]) for row in rows)
    dimensions = Counter(
        f'{row["width"]}x{row["height"]}'
        for row in rows
    )
    widths = Counter(int(row["width"]) for row in rows)
    heights = Counter(int(row["height"]) for row in rows)
    qualities = Counter(
        str(row["jpeg_quality_estimate"])
        if row["jpeg_quality_estimate"] is not None
        else "unavailable"
        for row in rows
    )
    return {
        "image_count": len(rows),
        "format_distribution": dict(sorted(formats.items())),
        "dimension_distribution": dict(sorted(dimensions.items())),
        "width_distribution": {
            str(width): count for width, count in sorted(widths.items())
        },
        "height_distribution": {
            str(height): count for height, count in sorted(heights.items())
        },
        "jpeg_quality_estimate_distribution": dict(sorted(qualities.items())),
        "numeric_confounder_summary": _numeric_summary(rows),
    }


def _shortcut_baseline(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Measure how well source metadata alone predicts the binary labels."""
    table = pd.DataFrame(rows)
    labels = table["label"].to_numpy()
    counts = np.bincount(labels, minlength=2)
    if int(counts.min()) < 4:
        raise ValueError(
            "The shortcut baseline needs at least four readable images per class."
        )

    feature_columns = ["format", *NUMERIC_CONFOUNDERS]
    features = table[feature_columns].copy()
    features["jpeg_quality_estimate"] = (
        features["jpeg_quality_estimate"].fillna(-1.0).astype(float)
    )
    categorical = ["format"]
    numeric = list(NUMERIC_CONFOUNDERS)
    preprocessing = ColumnTransformer(
        [
            ("format", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("numeric", StandardScaler(), numeric),
        ]
    )
    classifier = Pipeline(
        [
            ("metadata", preprocessing),
            (
                "classifier",
                LogisticRegression(max_iter=500, random_state=RANDOM_SEED),
            ),
        ]
    )
    train_features, test_features, train_labels, test_labels = train_test_split(
        features,
        labels,
        test_size=0.25,
        random_state=RANDOM_SEED,
        stratify=labels,
    )
    classifier.fit(train_features, train_labels)
    accuracy = float(
        accuracy_score(test_labels, classifier.predict(test_features))
    )
    majority_accuracy = float(np.max(counts) / counts.sum())
    warning_threshold = max(
        SHORTCUT_WARNING_THRESHOLD,
        majority_accuracy + 0.10,
    )
    warning = accuracy >= warning_threshold
    return {
        "model": "LogisticRegression",
        "features": feature_columns,
        "train_fraction": 0.75,
        "test_fraction": 0.25,
        "seed": RANDOM_SEED,
        "test_accuracy": accuracy,
        "majority_class_baseline_accuracy": majority_accuracy,
        "warning_threshold": warning_threshold,
        "warning": warning,
    }


def run_bias_audit(
    dataset_id: str,
    records: Sequence[ImageRecord],
    output_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Audit source metadata per class and persist the shortcut baseline report."""
    rows_by_class: Dict[str, List[Dict[str, object]]] = {
        "real": [],
        "fake": [],
    }
    unreadable = Counter()
    for record in records:
        if record.label not in rows_by_class:
            raise ValueError(f"Unsupported binary image label: {record.label!r}")
        try:
            metadata = _image_metadata(record.path)
        except (OSError, ValueError) as error:
            LOGGER.warning("Skipping unreadable audit image %s: %s", record.path, error)
            unreadable[record.label] += 1
            continue
        rows_by_class[record.label].append(
            {"label": 1 if record.label == "fake" else 0, **metadata}
        )

    if not all(rows_by_class.values()):
        raise ValueError("The audit requires readable images from both classes.")
    all_rows = rows_by_class["real"] + rows_by_class["fake"]
    shortcut = _shortcut_baseline(all_rows)
    report: Dict[str, object] = {
        "dataset_id": dataset_id,
        "audit_scope": "all supplied records",
        "per_class": {
            label: {
                **_class_summary(rows),
                "unreadable_count": int(unreadable[label]),
            }
            for label, rows in rows_by_class.items()
        },
        "shortcut_baseline": shortcut,
        "warning_note": (
            "Metadata-only accuracy is well above the chance baseline. "
            "The full detector may exploit source format, dimensions, file size, "
            "or JPEG quantization differences."
            if shortcut["warning"]
            else None
        ),
    }

    destination = (
        Path(output_path)
        if output_path is not None
        else RESULTS_DIR / dataset_id / "bias_audit.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    if shortcut["warning"]:
        LOGGER.warning(
            "\n"
            "!!!!!!!!!!!!!!!! SHORTCUT BIAS WARNING !!!!!!!!!!!!!!!!\n"
            "%s metadata-only accuracy is %.1f%% (warning threshold %.1f%%). "
            "Treat the image model's score with caution.\n"
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!",
            dataset_id,
            float(shortcut["test_accuracy"]) * 100,
            float(shortcut["warning_threshold"]) * 100,
        )
    return report


def _processed_shortcut_model(
    model_name: str,
):
    if model_name == "LogisticRegression":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(max_iter=500, random_state=RANDOM_SEED),
                ),
            ]
        )
    if model_name == "RandomForestClassifier":
        return RandomForestClassifier(
            n_estimators=64,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
    raise ValueError(f"Unknown processed shortcut model: {model_name!r}.")


def _write_processed_audit_markdown(
    report: Dict[str, object],
    path: Path,
) -> None:
    models = report["models"]
    lines = [
        "# BigGAN Processed-Image Shortcut Audit",
        "",
        f"- Real-image mode: `{report['real_mode']}`",
        f"- JPEG quality: `{report['reencode_jpeg_quality']}`",
        f"- Readable processed images: `{report['sample_count']}`",
        f"- Train/test split: `{report['train_fraction']:.0%}` / "
        f"`{report['test_fraction']:.0%}` (seed `{report['seed']}`)",
        "",
        (
            "Both classes are center-cropped to 128x128, then round-tripped "
            "through the same in-memory JPEG quality before these measurements."
            if report["real_mode"] == "crop"
            else "Real images are resized whole-image to 128x128 with INTER_AREA "
            "and fake geometry is left unchanged; both classes are then "
            "round-tripped through the same in-memory JPEG quality."
        ),
        "Original dimensions are retained only as explicit size/aspect features.",
        "",
        "| Classifier | Accuracy | ROC-AUC |",
        "|---|---:|---:|",
    ]
    for model_name, metrics in models.items():
        lines.append(
            f"| {model_name} | {metrics['accuracy']:.3f} | {metrics['roc_auc']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Features: re-encoded JPEG byte size, grayscale mean and standard "
            "deviation, grayscale Laplacian variance, and original width, height, "
            "aspect ratio, and pixel count. No filenames or paths are used.",
            "",
            "This is a shortcut baseline, not the image detector's performance.",
        ]
    )
    if report["warning"]:
        lines.extend(
            [
                "",
                f"> **WARNING:** At least one shortcut classifier exceeds "
                f"{PROCESSED_SHORTCUT_WARNING_THRESHOLD:.0%} accuracy. The "
                "processed dataset still contains strong class-correlated "
                "non-semantic signals.",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_processed_biggan_audit(
    records: Sequence[ImageRecord],
    real_mode: str = "crop",
    jpeg_quality: int = 90,
    output_json: Optional[Path] = None,
    output_markdown: Optional[Path] = None,
) -> Dict[str, object]:
    """Train metadata-style baselines on post-preprocessing image confounders."""
    if real_mode not in {"crop", "downscale"}:
        raise ValueError("real_mode must be 'crop' or 'downscale'.")
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("JPEG quality must be between 0 and 100.")

    feature_columns = [
        "reencoded_jpeg_bytes",
        "mean_intensity",
        "std_intensity",
        "laplacian_variance",
        "original_width",
        "original_height",
        "original_aspect_ratio",
        "original_pixel_count",
    ]
    rows = []
    skipped = Counter()
    for record in records:
        if record.label not in {"real", "fake"}:
            raise ValueError(f"Unsupported binary image label: {record.label!r}")
        try:
            original = _image_metadata(record.path)
            processed = preprocess_biggan_image(
                record.path,
                record.label,
                real_mode=real_mode,
                crop_size=128,
                jpeg_quality=jpeg_quality,
            )
        except (OSError, ValueError) as error:
            LOGGER.warning(
                "Skipping unreadable processed-audit image %s: %s",
                record.path,
                error,
            )
            skipped[record.label] += 1
            continue
        if processed is None:
            skipped[record.label] += 1
            continue

        gray = cv2.cvtColor(processed.image, cv2.COLOR_RGB2GRAY)
        height, width = gray.shape
        original_width = int(original["width"])
        original_height = int(original["height"])
        rows.append(
            {
                "label": 1 if record.label == "fake" else 0,
                "reencoded_jpeg_bytes": processed.jpeg_size_bytes,
                "mean_intensity": float(gray.mean()),
                "std_intensity": float(gray.std()),
                "laplacian_variance": float(
                    cv2.Laplacian(gray, cv2.CV_64F).var()
                ),
                "original_width": original_width,
                "original_height": original_height,
                "original_aspect_ratio": original_width / original_height,
                "original_pixel_count": original_width * original_height,
                "processed_width": int(width),
                "processed_height": int(height),
            }
        )

    counts = Counter(row["label"] for row in rows)
    if min(counts.get(0, 0), counts.get(1, 0)) < 4:
        raise ValueError(
            "The processed shortcut audit needs at least four readable images "
            "per class after preprocessing."
        )
    table = pd.DataFrame(rows)
    labels = table["label"].to_numpy(dtype=np.int64)
    features = table[feature_columns].astype(np.float64)
    train_features, test_features, train_labels, test_labels = train_test_split(
        features,
        labels,
        test_size=0.25,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    model_metrics = {}
    for model_name in ("LogisticRegression", "RandomForestClassifier"):
        classifier = _processed_shortcut_model(
            model_name,
        )
        classifier.fit(train_features, train_labels)
        scores = classifier.predict_proba(test_features)[:, 1]
        model_metrics[model_name] = {
            "accuracy": float(
                accuracy_score(test_labels, classifier.predict(test_features))
            ),
            "roc_auc": float(roc_auc_score(test_labels, scores)),
            "test_sample_count": int(len(test_labels)),
        }

    warning = any(
        metrics["accuracy"] > PROCESSED_SHORTCUT_WARNING_THRESHOLD
        for metrics in model_metrics.values()
    )
    report: Dict[str, object] = {
        "dataset_id": "biggan",
        "audit_type": "processed_image_shortcut_baseline",
        "real_mode": real_mode,
        "reencode_jpeg_quality": jpeg_quality,
        "processed_image_rule": (
            "both classes: center crop to 128x128"
            if real_mode == "crop"
            else "real: whole-image INTER_AREA resize to 128x128; skip if "
            "the original short side is below 128"
        ),
        "fake_image_rule": (
            "center crop to 128x128"
            if real_mode == "crop"
            else "leave geometry unchanged"
        ),
        "jpeg_rule": "both classes are JPEG-round-tripped in memory at the same quality",
        "feature_columns": feature_columns,
        "sample_count": len(rows),
        "class_counts": {"real": counts.get(0, 0), "fake": counts.get(1, 0)},
        "skipped_count": {"real": skipped["real"], "fake": skipped["fake"]},
        "train_fraction": 0.75,
        "test_fraction": 0.25,
        "seed": RANDOM_SEED,
        "warning_threshold_accuracy": PROCESSED_SHORTCUT_WARNING_THRESHOLD,
        "warning": warning,
        "models": model_metrics,
    }

    json_path = (
        Path(output_json)
        if output_json is not None
        else RESULTS_DIR / "biggan" / "audit_processed.json"
    )
    markdown_path = (
        Path(output_markdown)
        if output_markdown is not None
        else RESULTS_DIR / "biggan" / "audit_processed.md"
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    _write_processed_audit_markdown(report, markdown_path)

    if warning:
        high_scores = ", ".join(
            f"{name}={metrics['accuracy']:.1%}"
            for name, metrics in model_metrics.items()
            if metrics["accuracy"] > PROCESSED_SHORTCUT_WARNING_THRESHOLD
        )
        LOGGER.warning(
            "\n"
            "!!!!!!!!!!!!!!!! PROCESSED SHORTCUT WARNING !!!!!!!!!!!!!!!!\n"
            "Processed-image shortcut accuracy exceeds 65%%: %s. "
            "The profile may still exploit non-semantic dataset signals.\n"
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!",
            high_scores,
        )
    return report
