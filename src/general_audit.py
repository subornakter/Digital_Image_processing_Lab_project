"""General-profile generator and shortcut auditing."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import GENERAL_GENERATORS, RANDOM_SEED, RESULTS_DIR
from src.dataset import ImageRecord
from src.preprocessing import preprocess_general_image

LOGGER = logging.getLogger(__name__)
SHORTCUT_THRESHOLD = 0.65


def _image_info(path: Path) -> Dict[str, object]:
    with Image.open(path) as image:
        width, height = image.size
        image_format = (image.format or path.suffix.lstrip(".")).lower()
    return {
        "width": width,
        "height": height,
        "format": image_format,
        "file_size_bytes": path.stat().st_size,
        "aspect_ratio": width / height,
    }


def _baseline(features: pd.DataFrame, labels: np.ndarray) -> Dict[str, object]:
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        labels,
        test_size=0.25,
        random_state=RANDOM_SEED,
        stratify=labels,
    )
    models = {
        "LogisticRegression": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=500,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=64,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=1,
        ),
    }
    output = {}
    for name, model in models.items():
        model.fit(train_x, train_y)
        scores = model.predict_proba(test_x)[:, 1]
        output[name] = {
            "accuracy": float(
                accuracy_score(test_y, model.predict(test_x))
            ),
            "roc_auc": float(roc_auc_score(test_y, scores)),
            "test_sample_count": len(test_y),
        }
    return output


def run_general_audit(
    records: Sequence[ImageRecord],
    jpeg_quality: int = 90,
    output_json: Optional[Path] = None,
    output_markdown: Optional[Path] = None,
) -> Dict[str, object]:
    """Audit generator metadata and processed-image shortcut baselines."""
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("JPEG quality must be between 0 and 100.")

    source_rows: List[Dict[str, object]] = []
    processed_rows: List[Dict[str, object]] = []
    unreadable = Counter()
    per_generator: Dict[str, Dict[str, object]] = {}

    for record in records:
        generator = record.generator or (
            "MS_COCO" if record.label == "real" else "unknown"
        )
        try:
            info = _image_info(record.path)
            source_rows.append(
                {
                    "label": 1 if record.label == "fake" else 0,
                    "generator": generator,
                    **info,
                }
            )
        except (OSError, ValueError):
            unreadable[generator] += 1
            continue

        entry = per_generator.setdefault(
            generator,
            {
                "image_count": 0,
                "formats": Counter(),
                "widths": [],
                "heights": [],
                "file_sizes": [],
            },
        )
        entry["image_count"] += 1
        entry["formats"][info["format"]] += 1
        entry["widths"].append(info["width"])
        entry["heights"].append(info["height"])
        entry["file_sizes"].append(info["file_size_bytes"])

        processed = preprocess_general_image(
            record.path,
            crop_size=128,
            jpeg_quality=jpeg_quality,
        )
        if processed is None:
            unreadable[generator] += 1
            continue
        gray = cv2.cvtColor(processed.image, cv2.COLOR_RGB2GRAY)
        processed_rows.append(
            {
                "label": 1 if record.label == "fake" else 0,
                "generator": generator,
                "reencoded_jpeg_bytes": processed.jpeg_size_bytes,
                "mean_intensity": float(gray.mean()),
                "std_intensity": float(gray.std()),
                "laplacian_variance": float(
                    cv2.Laplacian(gray, cv2.CV_64F).var()
                ),
                "original_width": info["width"],
                "original_height": info["height"],
                "original_aspect_ratio": info["aspect_ratio"],
                "original_file_size_bytes": info["file_size_bytes"],
            }
        )

    source_table = pd.DataFrame(source_rows)
    if source_table.empty or source_table["label"].nunique() < 2:
        raise ValueError("The general audit requires readable real and fake images.")

    source_table["format_code"] = source_table["format"].map(
        lambda value: 1.0 if str(value).lower() in {"jpg", "jpeg"} else 0.0
    )
    metadata_features = source_table[
        [
            "width",
            "height",
            "aspect_ratio",
            "file_size_bytes",
            "format_code",
        ]
    ].astype(np.float64)
    metadata_labels = source_table["label"].to_numpy(dtype=np.int64)
    metadata_models = _baseline(metadata_features, metadata_labels)

    processed_table = pd.DataFrame(processed_rows)
    processed_columns = [
        "reencoded_jpeg_bytes",
        "mean_intensity",
        "std_intensity",
        "laplacian_variance",
        "original_width",
        "original_height",
        "original_aspect_ratio",
        "original_file_size_bytes",
    ]
    processed_models = _baseline(
        processed_table[processed_columns].astype(np.float64),
        processed_table["label"].to_numpy(dtype=np.int64),
    )

    def has_warning(models: Dict[str, Dict[str, object]]) -> bool:
        return any(
            metrics["accuracy"] > SHORTCUT_THRESHOLD
            for metrics in models.values()
        )

    warning = has_warning(metadata_models) or has_warning(processed_models)
    serialized_generators = {}
    for generator, entry in sorted(per_generator.items()):
        widths = entry["widths"]
        heights = entry["heights"]
        file_sizes = entry["file_sizes"]
        serialized_generators[generator] = {
            "image_count": entry["image_count"],
            "format_distribution": dict(sorted(entry["formats"].items())),
            "width_distribution": {
                "min": min(widths),
                "median": float(np.median(widths)),
                "max": max(widths),
            },
            "height_distribution": {
                "min": min(heights),
                "median": float(np.median(heights)),
                "max": max(heights),
            },
            "file_size_bytes": {
                "min": min(file_sizes),
                "median": float(np.median(file_sizes)),
                "max": max(file_sizes),
            },
            "unreadable_count": unreadable[generator],
        }

    report = {
        "dataset_id": "general",
        "audit_scope": "all supplied records",
        "jpeg_quality": jpeg_quality,
        "generators": serialized_generators,
        "expected_generators": list(GENERAL_GENERATORS),
        "source_metadata_shortcut_baseline": metadata_models,
        "processed_image_shortcut_baseline": processed_models,
        "warning_threshold_accuracy": SHORTCUT_THRESHOLD,
        "warning": warning,
        "audit_passed": not warning,
        "status": "reliable" if not warning else "shortcut-affected",
    }

    json_path = (
        output_json
        if output_json is not None
        else RESULTS_DIR / "general" / "audit_general.json"
    )
    markdown_path = (
        output_markdown
        if output_markdown is not None
        else RESULTS_DIR / "general" / "audit_general.md"
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    lines = [
        "# General-Profile Shortcut Audit",
        "",
        f"- JPEG quality: `{jpeg_quality}`",
        f"- Audit status: **{report['status']}**",
        f"- Warning threshold: accuracy > `{SHORTCUT_THRESHOLD:.0%}`",
        "",
        "## Generator distributions",
        "",
    ]
    for generator, details in serialized_generators.items():
        lines.append(
            f"- **{generator}**: {details['image_count']} images; "
            f"formats={details['format_distribution']}; "
            f"file size median={details['file_size_bytes']['median']:.0f} bytes."
        )
    lines.extend(["", "## Source-metadata shortcut baseline", ""])
    for name, metrics in metadata_models.items():
        lines.append(
            f"- {name}: accuracy={metrics['accuracy']:.3f}, "
            f"AUC={metrics['roc_auc']:.3f}"
        )
    lines.extend(["", "## Processed-image shortcut baseline", ""])
    for name, metrics in processed_models.items():
        lines.append(
            f"- {name}: accuracy={metrics['accuracy']:.3f}, "
            f"AUC={metrics['roc_auc']:.3f}"
        )
    if warning:
        lines.extend(
            [
                "",
                "> **LOUD WARNING:** A shortcut baseline exceeded 65% accuracy. "
                "The general profile must not be marked reliable.",
            ]
        )
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if warning:
        LOGGER.warning(
            "\n!!!!!!!!!!!!!!!! GENERAL SHORTCUT WARNING !!!!!!!!!!!!!!!!\n"
            "General-profile source or processed shortcut accuracy exceeded "
            "65%%. Status: shortcut-affected.\n"
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        )
    return report
