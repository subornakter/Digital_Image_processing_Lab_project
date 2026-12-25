"""Publication-quality plots for saved DIP experiments and image spectra.

The figures expose the classifier's measurable behavior: confusion counts,
ROC trade-offs, per-group ablations, resolution trends, feature embeddings,
and frequency signatures. Spectral plots use the same non-upscaled center
crop as training to keep the visual comparisons physically meaningful.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from config import RANDOM_SEED, RESULTS_DIR
from src.dataset import ImageRecord
from src.features._utils import to_gray_float
from src.features.frequency import radial_power_spectrum
from src.preprocessing import preprocess_image

LOGGER = logging.getLogger(__name__)


def _read_metrics(dataset_id: str) -> Dict[str, object]:
    """Load one dataset's saved evaluation metrics."""
    path = RESULTS_DIR / dataset_id / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def plot_dataset_evaluation(dataset_id: str) -> Dict[str, Path]:
    """Plot confusion matrix and ROC curve from a saved metrics JSON file."""
    metrics = _read_metrics(dataset_id)
    test_metrics = metrics["test"]
    output_dir = RESULTS_DIR / dataset_id
    output_dir.mkdir(parents=True, exist_ok=True)

    confusion = np.asarray(test_metrics["confusion_matrix"])
    labels = test_metrics["confusion_matrix_labels"]
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=axis,
    )
    axis.set(
        title=f"{dataset_id}: test confusion matrix",
        xlabel="Predicted",
        ylabel="Actual",
    )
    figure.tight_layout()
    confusion_path = output_dir / "confusion_matrix.png"
    figure.savefig(confusion_path, dpi=300, bbox_inches="tight")
    plt.close(figure)

    curve = test_metrics["roc_curve"]
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(
        curve["false_positive_rate"],
        curve["true_positive_rate"],
        linewidth=2,
        label=f"ROC-AUC = {test_metrics['roc_auc']:.3f}",
    )
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(
        title=f"{dataset_id}: test ROC curve",
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.legend(loc="lower right")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    roc_path = output_dir / "roc_curve.png"
    figure.savefig(roc_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return {"confusion_matrix": confusion_path, "roc_curve": roc_path}


def plot_random_forest_importance(dataset_id: str, top_n: int = 20) -> Path:
    """Plot the largest saved Random Forest feature importances."""
    path = RESULTS_DIR / dataset_id / "random_forest_feature_importance.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Random Forest importance table not found: {path}")
    table = pd.read_csv(path).nlargest(top_n, "importance").sort_values("importance")
    figure, axis = plt.subplots(figsize=(9, max(5, 0.28 * len(table))))
    axis.barh(table["feature"], table["importance"], color="#6366f1")
    axis.set(title=f"{dataset_id}: top Random Forest features", xlabel="Importance")
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    output_path = RESULTS_DIR / dataset_id / "feature_importance.png"
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_ablation_comparison(dataset_ids: Sequence[str]) -> Path:
    """Plot feature-group accuracy side-by-side across registered datasets."""
    if len(dataset_ids) < 2:
        raise ValueError("Ablation comparison needs at least two datasets.")
    tables = []
    for dataset_id in dataset_ids:
        path = RESULTS_DIR / dataset_id / "ablation.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Ablation table not found: {path}")
        table = pd.read_csv(path)
        table["dataset"] = dataset_id
        tables.append(table)
    combined = pd.concat(tables, ignore_index=True)
    figure, axis = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=combined,
        x="feature_group",
        y="accuracy",
        hue="dataset",
        errorbar=None,
        ax=axis,
    )
    axis.set(
        title="DIP feature-group accuracy by dataset",
        xlabel="Feature group",
        ylabel="Accuracy",
        ylim=(0, 1),
    )
    axis.tick_params(axis="x", rotation=20)
    axis.legend(title="Dataset")
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    output_path = RESULTS_DIR / "comparison" / "ablation_comparison.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_resolution_study() -> Path:
    """Plot accuracy against crop resolution for each DIP feature group."""
    path = RESULTS_DIR / "comparison" / "resolution_study.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Resolution-study table not found: {path}")
    table = pd.read_csv(path)
    figure, axis = plt.subplots(figsize=(9, 5))
    sns.lineplot(
        data=table,
        x="crop_size",
        y="accuracy",
        hue="feature_group",
        marker="o",
        ax=axis,
    )
    axis.set(
        title="DIP feature accuracy across crop resolutions",
        xlabel="Center-crop size (pixels)",
        ylabel="Accuracy",
        ylim=(0, 1),
    )
    axis.set_xticks(sorted(table["crop_size"].unique()))
    axis.grid(alpha=0.25)
    axis.legend(title="Feature group", bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.tight_layout()
    output_path = RESULTS_DIR / "comparison" / "resolution_study.png"
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_feature_embedding(
    features: pd.DataFrame,
    labels: Sequence[object],
    dataset_id: str,
    max_samples: int = 2_000,
    seed: int = RANDOM_SEED,
) -> Path:
    """Plot PCA and t-SNE embeddings for a deterministic sample of feature rows."""
    if len(features) != len(labels):
        raise ValueError("Feature rows and labels must have equal lengths.")
    if len(features) < 3:
        raise ValueError("At least three samples are required for an embedding.")
    if max_samples < 3:
        raise ValueError("max_samples must be at least three.")
    if len(features) > max_samples:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(len(features), size=max_samples, replace=False))
        features = features.iloc[indices]
        labels_array = np.asarray(labels)[indices]
    else:
        labels_array = np.asarray(labels)

    scaled = StandardScaler().fit_transform(features)
    pca = PCA(n_components=2, random_state=seed).fit_transform(scaled)
    perplexity = min(30.0, max(1.0, (len(features) - 1) / 3.0))
    tsne = TSNE(
        n_components=2,
        random_state=seed,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
    ).fit_transform(scaled)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, coordinates, title in (
        (axes[0], pca, "PCA"),
        (axes[1], tsne, "t-SNE"),
    ):
        for label in sorted(np.unique(labels_array), key=str):
            mask = labels_array == label
            axis.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=18,
                alpha=0.7,
                label=str(label),
            )
        axis.set(title=title, xlabel="Component 1", ylabel="Component 2")
        axis.legend(title="Class")
        axis.grid(alpha=0.15)
    figure.suptitle(f"{dataset_id}: DIP feature embedding")
    figure.tight_layout()
    output_path = RESULTS_DIR / dataset_id / "feature_embedding.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _average_spectral_data(
    records: Sequence[ImageRecord],
    crop_size: int,
    max_per_class: int,
    radial_bins: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Average log-magnitude images and radial spectra per semantic class."""
    outputs: Dict[str, Dict[str, np.ndarray]] = {}
    for label in ("real", "fake"):
        fft_images = []
        radial_curves = []
        for record in (item for item in records if item.label == label):
            image = preprocess_image(record.path, crop_size=crop_size)
            if image is None:
                continue
            gray = to_gray_float(image)
            shifted = np.fft.fftshift(np.fft.fft2(gray))
            fft_images.append(np.log1p(np.abs(shifted)))
            radial_curves.append(radial_power_spectrum(gray, bins=radial_bins))
            if len(fft_images) >= max_per_class:
                break
        if not fft_images:
            raise ValueError(
                f"No usable {label} images for average spectra at crop {crop_size}."
            )
        outputs[label] = {
            "fft_mean": np.mean(fft_images, axis=0),
            "radial_mean": np.mean(radial_curves, axis=0),
            "radial_std": np.std(radial_curves, axis=0),
            "sample_count": np.asarray([len(fft_images)]),
        }
    return outputs


def _draw_spectral_row(
    axes: Sequence[plt.Axes],
    dataset_id: str,
    data: Mapping[str, Mapping[str, np.ndarray]],
) -> None:
    """Draw real/fake mean spectra and radial mean±standard-deviation curve."""
    for axis, label in zip(axes[:2], ("real", "fake")):
        spectrum = data[label]["fft_mean"]
        axis.imshow(spectrum, cmap="magma", origin="lower")
        axis.set(
            title=f"{dataset_id}: {label} mean log |FFT|",
            xlabel="fx",
            ylabel="fy",
        )
    radial_axis = axes[2]
    radii = np.linspace(0.0, np.sqrt(0.5), len(data["real"]["radial_mean"]))
    for label, color in (("real", "#22d3ee"), ("fake", "#f43f5e")):
        mean = data[label]["radial_mean"]
        std = data[label]["radial_std"]
        radial_axis.plot(radii, mean, label=label, color=color, linewidth=2)
        radial_axis.fill_between(radii, mean - std, mean + std, color=color, alpha=0.18)
    radial_axis.set(
        title=f"{dataset_id}: radial power (mean ± std)",
        xlabel="Spatial frequency radius",
        ylabel="Mean log power",
    )
    radial_axis.legend()
    radial_axis.grid(alpha=0.2)


def plot_average_spectra(
    dataset_records: Mapping[str, Sequence[ImageRecord]],
    crop_sizes: Mapping[str, int],
    max_per_class: int = 500,
    radial_bins: int = 32,
) -> Path:
    """Save per-dataset and side-by-side mean FFT/radial-spectrum figures."""
    if set(dataset_records) != set(crop_sizes):
        raise ValueError("Every dataset needs a matching crop size.")
    if max_per_class < 1:
        raise ValueError("max_per_class must be positive.")
    spectral_data = {
        dataset_id: _average_spectral_data(
            records,
            crop_sizes[dataset_id],
            max_per_class,
            radial_bins,
        )
        for dataset_id, records in dataset_records.items()
    }

    for dataset_id, data in spectral_data.items():
        result_dir = RESULTS_DIR / dataset_id
        result_dir.mkdir(parents=True, exist_ok=True)
        figure, axes = plt.subplots(1, 3, figsize=(15, 4))
        _draw_spectral_row(axes, dataset_id, data)
        figure.tight_layout()
        output_path = result_dir / "spectral_analysis.png"
        figure.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(figure)
        np.savez_compressed(
            result_dir / "average_fft_spectra.npz",
            real_mean=data["real"]["fft_mean"],
            fake_mean=data["fake"]["fft_mean"],
        )

    comparison_dir = RESULTS_DIR / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    radial_rows = []
    for dataset_id, data in spectral_data.items():
        radii = np.linspace(0.0, np.sqrt(0.5), radial_bins)
        for label in ("real", "fake"):
            for index, (radius, mean, std) in enumerate(
                zip(
                    radii,
                    data[label]["radial_mean"],
                    data[label]["radial_std"],
                )
            ):
                radial_rows.append(
                    {
                        "dataset": dataset_id,
                        "label": label,
                        "radial_bin": index,
                        "frequency_radius": float(radius),
                        "mean_log_power": float(mean),
                        "std_log_power": float(std),
                        "sample_count": int(data[label]["sample_count"][0]),
                    }
                )
        pd.DataFrame(
            [
                row
                for row in radial_rows
                if row["dataset"] == dataset_id
            ]
        ).to_csv(
            RESULTS_DIR / dataset_id / "spectral_summary.csv",
            index=False,
        )
    pd.DataFrame(radial_rows).to_csv(
        comparison_dir / "spectral_summary.csv",
        index=False,
    )

    figure, axes = plt.subplots(
        len(spectral_data),
        3,
        figsize=(15, 4 * len(spectral_data)),
        squeeze=False,
    )
    for row, (dataset_id, data) in enumerate(spectral_data.items()):
        _draw_spectral_row(axes[row], dataset_id, data)
    figure.tight_layout()
    output_path = comparison_dir / "spectral_analysis.png"
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_saved_analysis(dataset_ids: Sequence[str]) -> Dict[str, Path]:
    """Generate all plots derivable from saved experiment tables and metrics."""
    outputs: Dict[str, Path] = {}
    for dataset_id in dataset_ids:
        outputs.update(
            {
                f"{dataset_id}_{name}": path
                for name, path in plot_dataset_evaluation(dataset_id).items()
            }
        )
        importance_path = (
            RESULTS_DIR / dataset_id / "random_forest_feature_importance.csv"
        )
        if importance_path.is_file():
            outputs[f"{dataset_id}_feature_importance"] = (
                plot_random_forest_importance(dataset_id)
            )
    outputs["ablation_comparison"] = plot_ablation_comparison(dataset_ids)
    resolution_path = RESULTS_DIR / "comparison" / "resolution_study.csv"
    if resolution_path.is_file():
        outputs["resolution_study"] = plot_resolution_study()
    return outputs
