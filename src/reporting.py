"""Write a concise, reproducible summary from completed experiments."""

import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd

from config import DATASETS, RESULTS_DIR


def _format_metric(value: object, percentage: bool = True) -> str:
    """Render a finite metric consistently, leaving missing values explicit."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(number):
        return "—"
    return f"{number:.1%}" if percentage else f"{number:.3f}"


def _markdown_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """Format a small table without requiring an optional Markdown package."""
    rendered = [[str(value).replace("|", "\\|") for value in row] for row in rows]
    widths = [
        max(len(header), *(len(row[index]) for row in rendered))
        for index, header in enumerate(headers)
    ]

    def format_row(values: Sequence[str]) -> str:
        return "| " + " | ".join(
            value.ljust(widths[index]) for index, value in enumerate(values)
        ) + " |"

    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join(
        [format_row(headers), separator]
        + [format_row(row) for row in rendered]
    )


def write_experiment_summary(
    results: Mapping[str, object],
    dataset_ids: Sequence[str],
) -> Path:
    """Persist key evaluation, ablation, resolution, and transfer results."""
    evaluations = results["evaluations"]
    ablations = results["ablations"]
    resolution = results["resolution_study"]
    cross_dataset = results["cross_dataset_generalization"]
    if not isinstance(evaluations, Mapping) or not isinstance(ablations, Mapping):
        raise TypeError("Experiment evaluations and ablations must be mappings.")
    if not isinstance(resolution, pd.DataFrame):
        raise TypeError("Resolution study must be a pandas DataFrame.")
    if not isinstance(cross_dataset, pd.DataFrame):
        raise TypeError("Cross-dataset results must be a pandas DataFrame.")

    metric_rows = []
    ablation_rows = []
    interpretations = []
    for dataset_id in dataset_ids:
        evaluation = evaluations[dataset_id]
        if not isinstance(evaluation, Mapping):
            raise TypeError(f"Evaluation for '{dataset_id}' must be a mapping.")
        test = evaluation["test"]
        if not isinstance(test, Mapping):
            raise TypeError(f"Test metrics for '{dataset_id}' must be a mapping.")
        metric_rows.append(
            [
                DATASETS[dataset_id].name,
                evaluation["best_model"],
                _format_metric(evaluation.get("decision_threshold")),
                test["sample_count"],
                _format_metric(test["accuracy"]),
                _format_metric(test["precision"]),
                _format_metric(test["recall"]),
                _format_metric(test["f1"]),
                _format_metric(test["roc_auc"]),
            ]
        )
        table = ablations[dataset_id]
        if not isinstance(table, pd.DataFrame):
            raise TypeError(f"Ablation results for '{dataset_id}' must be a DataFrame.")
        for row in table.itertuples(index=False):
            ablation_rows.append(
                [
                    DATASETS[dataset_id].name,
                    f"{row.crop_size} px",
                    row.feature_group,
                    _format_metric(row.accuracy),
                ]
            )
        best = table.loc[table["accuracy"].idxmax()]
        interpretations.append(
            f"- **{DATASETS[dataset_id].name}:** the strongest single-run "
            f"feature group was **{best['feature_group']}** at "
            f"{_format_metric(best['accuracy'])} accuracy."
        )

    resolution_rows = [
        [
            f"{row.crop_size} px",
            row.feature_group,
            _format_metric(row.accuracy),
        ]
        for row in resolution.itertuples(index=False)
    ]
    cross_rows = [
        [
            f"{DATASETS[row.train_dataset].name} → "
            f"{DATASETS[row.test_dataset].name}",
            _format_metric(row.in_domain_accuracy),
            _format_metric(row.cross_dataset_accuracy),
            _format_metric(row.accuracy_drop),
        ]
        for row in cross_dataset.itertuples(index=False)
    ]
    interpretation = "\n".join(interpretations)
    interpretation += (
        "\n\nCross-dataset scores measure transfer between these specific "
        "sources; they should be read alongside the in-domain test scores."
    )
    content = f"""# SignalSight experiment summary

Generated from the latest completed two-dataset run. Figures and source tables
are saved beside this report under `results/`.

## Held-out evaluation

{_markdown_table(
    [
        "Dataset",
        "Selected model",
        "Fake cutoff",
        "Test images",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC-AUC",
    ],
    metric_rows,
)}

## Feature-group ablation

{_markdown_table(["Dataset", "Crop", "DIP group", "Accuracy"], ablation_rows)}

## Resolution study — {DATASETS[dataset_ids[1]].name}

{_markdown_table(["Center crop", "DIP group", "Accuracy"], resolution_rows)}

## Cross-dataset transfer

{_markdown_table(
    [
        "Train → test",
        "In-domain accuracy",
        "Transfer accuracy",
        "Accuracy change",
    ],
    cross_rows,
)}

## Interpretation

The fake cutoff for each selected model is optimized on validation data using
F2 (beta=2), prioritizing fake-image recall over precision. This can increase
the number of real images flagged as generated.

{interpretation}

## Figures

- [Feature-group ablation](ablation_comparison.png)
- [Resolution study](resolution_study.png)
- [Average spectra and radial power](spectral_analysis.png)
"""
    content += "\n".join(
        (
            f"- [{DATASETS[dataset_id].name} — confusion matrix]"
            f"(../{dataset_id}/confusion_matrix.png)\n"
            f"- [{DATASETS[dataset_id].name} — ROC curve]"
            f"(../{dataset_id}/roc_curve.png)\n"
            f"- [{DATASETS[dataset_id].name} — PCA and t-SNE]"
            f"(../{dataset_id}/feature_embedding.png)"
        )
        for dataset_id in dataset_ids
    )
    jpeg_report = RESULTS_DIR / "comparison" / "reencode_jpeg_comparison.md"
    if jpeg_report.is_file():
        content += (
            "\n\n## JPEG re-encoding comparison\n\n"
            "See the [before/after preprocessing report]"
            "(reencode_jpeg_comparison.md).\n"
        )
    output_path = RESULTS_DIR / "comparison" / "summary.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path


def record_reencode_jpeg_comparison(
    dataset_id: str,
    quality: int,
    before: Mapping[str, object],
    after: Mapping[str, object],
) -> Path:
    """Persist before/after metrics and regenerate the JPEG comparison report."""
    if dataset_id not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_id}'.")
    if not 0 <= quality <= 100:
        raise ValueError("JPEG re-encode quality must be between 0 and 100.")

    def compact_evaluation(result: Mapping[str, object]) -> dict:
        test = result.get("test")
        if not isinstance(test, Mapping):
            raise TypeError("Each comparison result must contain test metrics.")
        return {
            "best_model": result.get("best_model", "unknown"),
            "evaluation_split": result.get("evaluation_split", "unknown"),
            "sample_count": int(test["sample_count"]),
            "accuracy": float(test["accuracy"]),
            "precision": float(test["precision"]),
            "recall": float(test["recall"]),
            "f1": float(test["f1"]),
            "roc_auc": float(test["roc_auc"]),
        }

    comparison_dir = RESULTS_DIR / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    data_path = comparison_dir / "reencode_jpeg_comparison.json"
    comparisons = {}
    if data_path.is_file():
        existing = json.loads(data_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            raise ValueError(f"Malformed JPEG comparison data at {data_path}.")
        comparisons.update(existing)
    comparisons[dataset_id] = {
        "dataset_id": dataset_id,
        "jpeg_quality": quality,
        "before": compact_evaluation(before),
        "after": compact_evaluation(after),
    }
    data_path.write_text(
        json.dumps(comparisons, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    rows = []
    for current_dataset, comparison in sorted(comparisons.items()):
        if current_dataset not in DATASETS:
            raise ValueError(
                f"Unknown dataset '{current_dataset}' in {data_path}."
            )
        current_quality = int(comparison["jpeg_quality"])
        stages = (
            ("before", "Original encoding"),
            ("after", f"JPEG q{current_quality}"),
        )
        for stage, label in stages:
            evaluation = comparison[stage]
            rows.append(
                [
                    DATASETS[current_dataset].name,
                    label,
                    evaluation["best_model"],
                    evaluation["sample_count"],
                    _format_metric(evaluation["accuracy"]),
                    _format_metric(evaluation["precision"]),
                    _format_metric(evaluation["recall"]),
                    _format_metric(evaluation["f1"]),
                    _format_metric(evaluation["roc_auc"]),
                ]
            )
    content = f"""# JPEG re-encoding comparison

Generated by `python main.py train --dataset <profile> --reencode-jpeg-quality <quality>`.
For each profile, the original and JPEG-standardized runs use the same supplied
records, crop size, deterministic split seed, model-selection procedure, and
held-out partition. Only image preprocessing differs.

{_markdown_table(
    [
        "Dataset",
        "Preprocessing",
        "Selected model",
        "Test images",
        "Accuracy",
        "Precision",
        "Fake recall",
        "F1",
        "ROC-AUC",
    ],
    rows,
)}

The metadata-only audit is a separate shortcut baseline; these model results do
not prove that all dataset-source confounders have been removed.
"""
    report_path = comparison_dir / "reencode_jpeg_comparison.md"
    report_path.write_text(content, encoding="utf-8")
    experiment_summary = comparison_dir / "summary.md"
    if experiment_summary.is_file():
        existing_summary = experiment_summary.read_text(encoding="utf-8")
        marker = "\n## JPEG re-encoding comparison\n"
        if marker in existing_summary:
            existing_summary = existing_summary.split(marker, 1)[0].rstrip()
        existing_summary += (
            "\n\n## JPEG re-encoding comparison\n\n"
            "See the [before/after preprocessing report]"
            "(reencode_jpeg_comparison.md).\n"
        )
        experiment_summary.write_text(existing_summary, encoding="utf-8")
    return report_path
