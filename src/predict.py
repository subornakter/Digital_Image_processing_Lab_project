"""Inference and visual DIP aids for one profile-specific image input.

Prediction reuses the saved feature order and fitted classifier pipeline.
Diagnostic maps are visual aids, not causal explanations, and preprocessing
never upscales the source image.
"""

import base64
import io
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import matplotlib
from PIL import Image

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pywt
import joblib
import pandas as pd

from config import (
    DATASETS,
    INCONCLUSIVE_MARGIN,
    MODELS_DIR,
    RESULTS_DIR,
)
from src.features._utils import to_gray_float
from src.features.edge import canny_edge_map
from src.features.extractor import extract_all_features
from src.features.frequency import radial_power_spectrum
from src.features.noise import wavelet_denoise
from src.features.texture import lbp_map
from src.preprocessing import (
    prepare_inference_image,
    prepare_general_rgb,
    read_rgb,
    reencode_rgb_as_jpeg,
)

def _normalized_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize arbitrary finite feature maps for transparent PNG diagnostics."""
    values = np.nan_to_num(
        np.asarray(image, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    low, high = float(values.min()), float(values.max())
    if high - low <= 1e-12:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.round((values - low) * (255.0 / (high - low))).astype(np.uint8)


def _png_base64(image: np.ndarray, color_map: Optional[int] = None) -> str:
    """Encode a grayscale or BGR diagnostic map as base64 PNG."""
    normalized = _normalized_uint8(image)
    if color_map is not None:
        normalized = cv2.applyColorMap(normalized, color_map)
    success, encoded = cv2.imencode(".png", normalized)
    if not success:
        raise RuntimeError("Could not encode a diagnostic image as PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _rgb_png_base64(image: np.ndarray) -> str:
    """Encode an RGB image without rescaling its pixel values."""
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".png", image_bgr)
    if not success:
        raise RuntimeError("Could not encode the model input as PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _figure_base64(figure: plt.Figure) -> str:
    """Render a matplotlib figure to base64 PNG and release its resources."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=160, bbox_inches="tight")
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _jpeg_quality_estimate(image_path: Path) -> Tuple[Optional[str], Optional[int]]:
    """Return decoded format and an approximate JPEG quality from quantization."""
    with Image.open(image_path) as image:
        image_format = image.format.lower() if image.format else None
        if image_format != "jpeg" or not image.quantization:
            return image_format, None
        quantization = np.asarray(image.quantization.get(0, []), dtype=np.float64)
    standard_luma = np.asarray(
        [
            16, 11, 10, 16, 24, 40, 51, 61,
            12, 12, 14, 19, 26, 58, 60, 55,
            14, 13, 16, 24, 40, 57, 69, 56,
            14, 17, 22, 29, 51, 87, 80, 62,
            18, 22, 37, 56, 68, 109, 103, 77,
            24, 35, 55, 64, 81, 104, 113, 92,
            49, 64, 78, 87, 103, 121, 120, 101,
            72, 92, 95, 98, 112, 100, 103, 99,
        ],
        dtype=np.float64,
    )
    if quantization.size != standard_luma.size:
        return image_format, None
    valid = standard_luma > 0
    scale = float(np.median(quantization[valid] / standard_luma[valid]))
    estimate = 100.0 - 50.0 * scale if scale <= 1.0 else 50.0 / scale
    return image_format, int(np.clip(round(estimate), 1, 100))


def _diagnostic_images(
    crop_rgb: np.ndarray,
    dataset_id: str,
) -> Tuple[Dict[str, str], np.ndarray, Dict[str, Dict[str, float]], bool]:
    """Create visual aids and statistics from the model's analyzed image."""
    gray = to_gray_float(crop_rgb)
    fft = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gray))))
    denoised = wavelet_denoise(gray)
    residual = np.abs(gray - denoised)
    residual_stats = {
        "mean": float(np.mean(residual)),
        "std": float(np.std(residual)),
        "max": float(np.max(residual)),
    }
    approximation, (horizontal, vertical, diagonal) = pywt.dwt2(gray, "db2")
    wavelet_tiles = np.block(
        [
            [_normalized_uint8(approximation), _normalized_uint8(horizontal)],
            [_normalized_uint8(vertical), _normalized_uint8(diagonal)],
        ]
    )
    radial = radial_power_spectrum(gray, bins=32)
    figure, axis = plt.subplots(figsize=(5, 3))
    radii = np.linspace(0.0, np.sqrt(0.5), len(radial))
    axis.plot(radii, radial, color="#fbbf24", linewidth=2, label="Analyzed image")
    spectral_path = RESULTS_DIR / dataset_id / "spectral_summary.csv"
    reference_available = False
    if spectral_path.is_file():
        spectral = pd.read_csv(spectral_path)
        if {"label", "frequency_radius", "mean_log_power", "std_log_power"} <= set(
            spectral.columns
        ):
            for label, color in (("real", "#22d3ee"), ("fake", "#f43f5e")):
                reference = spectral.loc[spectral["label"] == label].sort_values(
                    "frequency_radius"
                )
                if reference.empty:
                    continue
                reference_radii = reference["frequency_radius"].to_numpy()
                mean = reference["mean_log_power"].to_numpy()
                std = reference["std_log_power"].to_numpy()
                axis.plot(
                    reference_radii,
                    mean,
                    color=color,
                    linewidth=1.5,
                    label=f"Training average {label}",
                )
                axis.fill_between(
                    reference_radii,
                    mean - std,
                    mean + std,
                    color=color,
                    alpha=0.12,
                )
                reference_available = True
    axis.set(
        title="Radial power: image vs training averages",
        xlabel="Spatial frequency radius",
        ylabel="Mean log power",
    )
    axis.legend(fontsize=7)
    axis.grid(alpha=0.25)

    ela_success, ela_encoded = cv2.imencode(
        ".jpg",
        cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 90],
    )
    if not ela_success:
        raise RuntimeError("Could not encode the analyzed image for ELA.")
    ela_decoded = cv2.imdecode(ela_encoded, cv2.IMREAD_COLOR)
    if ela_decoded is None:
        raise RuntimeError("Could not decode the ELA comparison image.")
    ela_rgb = cv2.cvtColor(ela_decoded, cv2.COLOR_BGR2RGB)
    ela_residual = np.abs(
        crop_rgb.astype(np.int16) - ela_rgb.astype(np.int16)
    ).astype(np.uint8)
    ela_stats = {
        "mean": float(np.mean(ela_residual)),
        "std": float(np.std(ela_residual)),
        "max": float(np.max(ela_residual)),
    }
    images = {
        "fft_spectrum": _png_base64(fft, cv2.COLORMAP_TURBO),
        "radial_power_spectrum": _figure_base64(figure),
        "noise_residual": _png_base64(residual, cv2.COLORMAP_INFERNO),
        "wavelet_subbands": _png_base64(wavelet_tiles),
        "lbp_map": _png_base64(lbp_map(crop_rgb)),
        "edge_map": _png_base64(canny_edge_map(crop_rgb)),
        "ela_map": _png_base64(ela_residual, cv2.COLORMAP_INFERNO),
    }
    return (
        images,
        radial,
        {"noise_residual": residual_stats, "ela": ela_stats},
        reference_available,
    )


def _load_model_metadata(
    dataset_id: str,
    model_path: Optional[Path],
    metadata_path: Optional[Path],
) -> Tuple[object, Dict[str, object]]:
    """Load a persisted classifier and its feature schema."""
    model_dir = MODELS_DIR / dataset_id
    resolved_metadata_path = (
        Path(metadata_path) if metadata_path else model_dir / "metadata.json"
    )
    if not resolved_metadata_path.is_file():
        raise FileNotFoundError(
            f"Model metadata not found at {resolved_metadata_path}."
        )
    with resolved_metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    if (
        dataset_id == "cifake"
        and metadata.get("model_type") == "pytorch_cnn"
        and metadata_path is None
    ):
        raise FileNotFoundError(
            "The active CIFAKE profile must be the classical DIP model. "
            "Train it with `python main.py train --dataset cifake`; the CNN "
            "is stored separately as a deep-learning baseline."
        )
    required_keys = {"crop_size", "feature_columns", "feature_groups"}
    missing = required_keys - metadata.keys()
    if missing:
        raise ValueError(f"Model metadata is missing required keys: {sorted(missing)}")

    model_type = metadata.get("model_type", "sklearn")
    if model_path is not None:
        resolved_model_path = Path(model_path)
    elif metadata.get("model_path"):
        resolved_model_path = Path(str(metadata["model_path"]))
        if not resolved_model_path.is_absolute():
            resolved_model_path = model_dir / resolved_model_path
    elif model_type == "pytorch_cnn":
        resolved_model_path = model_dir / "cifake_cnn.pt"
    else:
        resolved_model_path = model_dir / "best_model.joblib"
    if not resolved_model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {resolved_model_path}. Train "
            f"'{dataset_id}' before predicting."
        )

    if model_type == "pytorch_cnn":
        from src.deep_learning import load_cifake_cnn

        model = load_cifake_cnn(resolved_model_path)
    elif model_type in {"sklearn", "classical_ml"}:
        model = joblib.load(resolved_model_path)
    else:
        raise ValueError(f"Unsupported model type in metadata: {model_type!r}.")
    return model, metadata


def _score_crop(
    crop_rgb: np.ndarray,
    model: object,
    metadata: Dict[str, object],
) -> Tuple[float, Dict[str, float]]:
    """Return a fake probability and extracted features for one model-sized crop."""
    if metadata.get("model_type", "sklearn") == "pytorch_cnn":
        from src.deep_learning import predict_cifake_fake_probability

        fake_probability = predict_cifake_fake_probability(model, crop_rgb)
        return fake_probability, {}

    extracted = extract_all_features(crop_rgb)
    feature_columns = list(metadata["feature_columns"])
    missing_features = [name for name in feature_columns if name not in extracted]
    if missing_features:
        raise ValueError(
            f"Feature extractor is missing model inputs: {missing_features[:5]}"
        )
    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "The selected model does not provide calibrated probabilities."
        )
    feature_vector = pd.DataFrame(
        [[extracted[name] for name in feature_columns]],
        columns=feature_columns,
    )
    classes = np.asarray(model.classes_)
    positive_indices = np.flatnonzero(classes == 1)
    if positive_indices.size != 1:
        raise ValueError("The model must expose a fake class labeled 1.")
    fake_probability = float(
        model.predict_proba(feature_vector)[0, int(positive_indices[0])]
    )
    return fake_probability, extracted


def _resolve_threshold(
    metadata: Dict[str, object],
    sensitivity: str,
) -> float:
    """Resolve and validate the user-selected operating point."""
    if sensitivity not in {"high_recall", "balanced"}:
        raise ValueError("Sensitivity must be 'high_recall' or 'balanced'.")
    thresholds = metadata.get("thresholds", {})
    if not isinstance(thresholds, dict):
        raise ValueError("Model thresholds must be a mapping.")
    default_threshold = metadata.get("decision_threshold", 0.5)
    threshold = thresholds.get(sensitivity, default_threshold)
    decision_threshold = float(threshold)
    if not np.isfinite(decision_threshold) or not 0 <= decision_threshold <= 1:
        raise ValueError("Model decision threshold must be between 0 and 1.")
    return decision_threshold


def _verdict_for_probability(
    probability: float,
    threshold: float,
    margin: float,
) -> Tuple[str, str]:
    """Return a hedged three-state verdict around the calibrated threshold."""
    lower_bound = max(0.0, threshold - margin)
    upper_bound = min(1.0, threshold + margin)
    if probability < lower_bound:
        return "likely_real", "Likely Real"
    if probability > upper_bound:
        return "likely_ai_generated", "Likely AI-Generated"
    return "inconclusive", "Inconclusive"


def _profile_verdict_guardrail(
    dataset_id: str,
) -> Optional[Dict[str, object]]:
    """Block categorical General verdicts until its shortcut audit passes."""
    if dataset_id != "general":
        return None
    audit_path = RESULTS_DIR / "general" / "audit_general.json"
    if not audit_path.is_file():
        status = "not audited"
        audit_passed = False
    else:
        with audit_path.open("r", encoding="utf-8") as file:
            audit = json.load(file)
        status = str(audit.get("status", "unknown"))
        audit_passed = audit.get("audit_passed") is True and status == "reliable"
    if audit_passed:
        return None
    return {
        "force_inconclusive": True,
        "status": status,
        "reason": (
            "The General profile's shortcut audit has not passed "
            f"(status: {status}). Its score may reflect dataset bias, so no "
            "Likely Real or Likely AI-Generated verdict is shown."
        ),
    }


def _score_patch_views(
    source_rgb: np.ndarray,
    model: object,
    metadata: Dict[str, object],
    dataset_id: str,
    threshold: float,
) -> Dict[str, object]:
    """Score one full view or a bounded grid of overlapping model-sized crops."""
    crop_size = int(metadata["crop_size"])
    dataset = DATASETS.get(dataset_id)
    height, width = source_rgb.shape[:2]
    patch_inputs = []
    if dataset and dataset.inference_mode == "whole_image_area_downscale":
        image = prepare_inference_image(source_rgb, dataset_id, crop_size)
        if image is None:
            raise ValueError("Image is smaller than the CIFAKE model input.")
        patch_inputs.append((0, 0, width, height, image))
    else:
        x_positions = _patch_positions(width, crop_size, max_grid=4)
        y_positions = _patch_positions(height, crop_size, max_grid=4)
        for y in y_positions:
            for x in x_positions:
                crop = source_rgb[y : y + crop_size, x : x + crop_size]
                patch_inputs.append((x, y, crop_size, crop_size, crop))

    patches = []
    probabilities = []
    for x, y, patch_width, patch_height, crop in patch_inputs:
        if dataset_id == "general":
            processed = prepare_general_rgb(
                crop,
                crop_size,
                int(metadata.get("reencode_jpeg_quality", 90)),
            )
            if processed is None:
                raise ValueError("Image is smaller than the general model input.")
            crop = processed.image
        probability, _ = _score_crop(crop, model, metadata)
        probabilities.append(probability)
        patches.append(
            {
                "x": x,
                "y": y,
                "width": patch_width,
                "height": patch_height,
                "fake_probability": probability,
            }
        )
    histogram_counts, histogram_edges = np.histogram(
        probabilities,
        bins=np.linspace(0.0, 1.0, 11),
    )
    values = np.asarray(probabilities, dtype=np.float64)
    return {
        "patches": patches,
        "mean_fake_probability": float(values.mean()),
        "std_fake_probability": float(values.std()),
        "ai_vote_count": int(np.count_nonzero(values >= threshold)),
        "patch_count": int(values.size),
        "histogram": [
            {
                "bin_start": float(histogram_edges[index]),
                "bin_end": float(histogram_edges[index + 1]),
                "count": int(histogram_counts[index]),
            }
            for index in range(len(histogram_counts))
        ],
    }


def _reliability_assessment(
    dataset_id: str,
    source_width: int,
    source_height: int,
    crop_size: int,
    jpeg_quality: Optional[int],
    patch_std: float,
    image_domain: Optional[str],
    verdict_guardrail: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Summarize measurable out-of-domain checks without guessing image content."""
    dataset = DATASETS.get(dataset_id)
    if dataset is None:
        profile_description = "an unregistered test profile"
        domain_id = None
    else:
        profile_description = dataset.profile
        domain_id = dataset.domain_id
    allowed_domains = {"cifake_objects", "faces", "imagenet_objects"}
    if image_domain is not None and image_domain not in allowed_domains:
        raise ValueError(
            "Image domain must be cifake_objects, faces, or imagenet_objects."
        )
    warnings = []
    if verdict_guardrail is not None:
        warnings.append(
            {
                "code": "profile_shortcut_audit_failed",
                "severity": "high",
                "title": "Profile shortcut audit has not passed",
                "explanation": str(verdict_guardrail["reason"]),
            }
        )
    short_edge = min(source_width, source_height)
    resolution_ratio = short_edge / crop_size
    if resolution_ratio > 8:
        warnings.append(
            {
                "code": "resolution_far_above_training",
                "severity": "medium",
                "title": "Resolution differs substantially",
                "explanation": (
                    f"The shortest image edge is {resolution_ratio:.1f}× the "
                    f"{crop_size}px model input; fine detail may not match training."
                ),
            }
        )
    elif resolution_ratio > 4:
        warnings.append(
            {
                "code": "resolution_above_training",
                "severity": "medium",
                "title": "Higher-resolution source",
                "explanation": (
                    f"The model input is {crop_size}px while the shortest source "
                    f"edge is {short_edge}px; resizing or cropping may shift signals."
                ),
            }
        )
    aspect_ratio = max(source_width, source_height) / min(source_width, source_height)
    if aspect_ratio > 3.0:
        warnings.append(
            {
                "code": "extreme_aspect_ratio",
                "severity": "medium",
                "title": "Very unusual aspect ratio",
                "explanation": (
                    "This wide or tall framing differs from the mostly square "
                    "training images and may omit context in a center crop."
                ),
            }
        )
    elif aspect_ratio > 2.0:
        warnings.append(
            {
                "code": "unusual_aspect_ratio",
                "severity": "medium",
                "title": "Unusual aspect ratio",
                "explanation": (
                    "The image is much wider or taller than the square training "
                    "input; the analyzed crop may not represent the full scene."
                ),
            }
        )
    if jpeg_quality is not None:
        if jpeg_quality <= 40:
            severity = "medium"
            title = "Strong JPEG compression"
        elif jpeg_quality <= 65:
            severity = "medium"
            title = "JPEG compression present"
        else:
            severity = "info"
            title = "JPEG-compressed source"
        warnings.append(
            {
                "code": "jpeg_compression",
                "severity": severity,
                "title": title,
                "explanation": (
                    f"Estimated JPEG quality is {jpeg_quality}/100; this "
                    "approximation can vary by encoder."
                ),
            }
        )
    if image_domain is not None and image_domain != domain_id:
        warnings.append(
            {
                "code": "domain_mismatch",
                "severity": "high",
                "title": "Selected image domain does not match",
                "explanation": (
                    f"This profile was trained for {profile_description}; the selected "
                    "image category differs."
                ),
            }
        )
    else:
        warnings.append(
            {
                "code": "profile_domain",
                "severity": "info",
                "title": "Profile-specific training domain",
                "explanation": (
                    f"Training data primarily contains {profile_description}. "
                    "A different subject type may lower reliability."
                ),
            }
        )
    if patch_std >= 0.20:
        warnings.append(
            {
                "code": "patch_disagreement_high",
                "severity": "medium",
                "title": "Patch scores vary substantially",
                "explanation": (
                    "Different image regions produce noticeably different "
                    "probabilities, so the overall estimate is less stable."
                ),
            }
        )
    elif patch_std >= 0.10:
        warnings.append(
            {
                "code": "patch_disagreement",
                "severity": "medium",
                "title": "Patch scores vary",
                "explanation": (
                    "Some analyzed regions produce different probabilities; "
                    "treat the image-level estimate cautiously."
                ),
            }
        )

    high_count = sum(item["severity"] == "high" for item in warnings)
    medium_count = sum(item["severity"] == "medium" for item in warnings)
    level = "Low" if high_count or medium_count >= 2 or patch_std >= 0.20 else (
        "Medium" if medium_count or patch_std >= 0.10 else "High"
    )
    if verdict_guardrail is not None:
        reason = "The General profile has not passed its shortcut audit."
    elif any(item["code"] == "domain_mismatch" for item in warnings):
        reason = "The selected subject category differs from this profile's training domain."
    elif patch_std >= 0.20:
        reason = "Patch scores vary substantially across image regions."
    elif medium_count >= 2:
        reason = "Several context checks suggest caution with this estimate."
    elif medium_count:
        reason = "One context check may limit how well this estimate generalizes."
    else:
        reason = "No major resolution, framing, compression, or patch-disagreement concern was found."
    return {
        "level": level,
        "reason": reason,
        "warnings": warnings,
        "checks": {
            "aspect_ratio": float(aspect_ratio),
            "resolution_ratio_to_model_input": float(resolution_ratio),
            "jpeg_quality_estimate": jpeg_quality,
            "patch_probability_std": float(patch_std),
        },
    }


def _model_performance(dataset_id: str) -> Dict[str, object]:
    """Read the saved benchmark for the active profile with its protocol label."""
    metrics_path = RESULTS_DIR / dataset_id / "metrics.json"
    if not metrics_path.is_file():
        return {
            "accuracy": None,
            "fake_recall": None,
            "protocol_label": "benchmark metrics unavailable",
        }
    with metrics_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)
    test_metrics = metrics.get("test")
    if not isinstance(test_metrics, dict):
        test_metrics = metrics.get("internal_holdout")
    if not isinstance(test_metrics, dict):
        raise ValueError(f"Malformed held-out metrics at {metrics_path}.")
    split = str(
        metrics.get(
            "evaluation_split",
            metrics.get("protocol", "saved held-out split"),
        )
    )
    split_lower = split.lower()
    if "official" in split_lower and "test" in split_lower:
        protocol = "official test split"
    elif "holdout" in split_lower:
        protocol = "internal holdout from train records"
    else:
        protocol = split
    return {
        "accuracy": test_metrics.get("accuracy"),
        "fake_recall": test_metrics.get("recall"),
        "protocol_label": protocol,
        "evaluation_split": split,
        "tooltip": (
            "Benchmark performance describes this profile's evaluation set; "
            "it does not establish performance on unseen generators."
        ),
    }


def _patch_positions(length: int, crop_size: int, max_grid: int) -> list[int]:
    """Choose evenly spaced patch origins spanning one image dimension."""
    span = length - crop_size
    if span < 0:
        raise ValueError(
            f"Image dimension {length}px is smaller than the required "
            f"{crop_size}px model crop."
        )
    if span == 0:
        return [0]
    count = min(max_grid, int(np.ceil(span / max(crop_size / 2, 1))) + 1)
    return sorted(set(np.linspace(0, span, count).round().astype(int).tolist()))


def patch_heatmap(image_rgb: np.ndarray, dataset_id: str) -> Dict[str, object]:
    """Score overlapping model-sized image patches without retaining the image."""
    model, metadata = _load_model_metadata(
        dataset_id,
        model_path=None,
        metadata_path=None,
    )
    source = np.asarray(image_rgb)
    if source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.uint8:
        raise ValueError("Patch analysis requires a decoded 8-bit RGB image.")
    reencode_jpeg_quality = metadata.get("reencode_jpeg_quality")
    if reencode_jpeg_quality is not None and dataset_id != "general":
        source = reencode_rgb_as_jpeg(source, int(reencode_jpeg_quality))
    height, width = source.shape[:2]
    crop_size = int(metadata["crop_size"])
    threshold = _resolve_threshold(metadata, "balanced")
    patch_result = _score_patch_views(source, model, metadata, dataset_id, threshold)
    x_positions = {int(patch["x"]) for patch in patch_result["patches"]}
    y_positions = {int(patch["y"]) for patch in patch_result["patches"]}
    return {
        "dataset_id": dataset_id,
        "model": metadata.get("best_model", "unknown"),
        "model_crop_size": crop_size,
        "source_size": {"width": width, "height": height},
        "grid_size": {"columns": len(x_positions), "rows": len(y_positions)},
        **patch_result,
    }


def predict_image(
    image_path: Path,
    dataset_id: str,
    model_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
    sensitivity: str = "balanced",
    image_domain: Optional[str] = None,
) -> Dict[str, object]:
    """Estimate the likely image class and return report-ready evidence fields."""
    model, metadata = _load_model_metadata(
        dataset_id,
        model_path=model_path,
        metadata_path=metadata_path,
    )
    source_rgb = read_rgb(Path(image_path))
    if source_rgb is None:
        raise ValueError("The uploaded image could not be decoded.")
    source_height, source_width = source_rgb.shape[:2]
    crop_size = int(metadata["crop_size"])
    reencode_jpeg_quality = metadata.get("reencode_jpeg_quality")
    if reencode_jpeg_quality is not None and dataset_id != "general":
        source_rgb = reencode_rgb_as_jpeg(
            source_rgb,
            int(reencode_jpeg_quality),
        )
    if dataset_id == "general":
        processed = prepare_general_rgb(
            source_rgb,
            crop_size,
            int(reencode_jpeg_quality or 90),
        )
        crop_rgb = processed.image if processed is not None else None
    elif dataset_id in DATASETS:
        crop_rgb = prepare_inference_image(source_rgb, dataset_id, crop_size)
    else:
        if source_height >= crop_size and source_width >= crop_size:
            top = (source_height - crop_size) // 2
            left = (source_width - crop_size) // 2
            crop_rgb = source_rgb[top : top + crop_size, left : left + crop_size].copy()
        else:
            crop_rgb = None
    if crop_rgb is None:
        raise ValueError(
            f"Image is {source_width}x{source_height}, smaller than the "
            f"required {crop_size}x{crop_size} crop. Upscaling is disabled."
        )

    fake_probability, extracted = _score_crop(crop_rgb, model, metadata)
    decision_threshold = _resolve_threshold(metadata, sensitivity)
    is_fake = fake_probability >= decision_threshold
    label = "AI-GENERATED" if is_fake else "REAL"
    confidence = fake_probability if is_fake else 1.0 - fake_probability
    verdict_state, verdict = _verdict_for_probability(
        fake_probability,
        decision_threshold,
        INCONCLUSIVE_MARGIN,
    )
    verdict_guardrail = _profile_verdict_guardrail(dataset_id)
    if verdict_guardrail is not None:
        label = "INCONCLUSIVE"
        verdict_state = "inconclusive"
        verdict = "Inconclusive"
    all_thresholds = {
        operating_point: _resolve_threshold(metadata, operating_point)
        for operating_point in ("balanced", "high_recall")
    }

    patch_analysis = _score_patch_views(
        source_rgb,
        model,
        metadata,
        dataset_id,
        decision_threshold,
    )

    feature_summary: Dict[str, Dict[str, float]] = {}
    if extracted:
        for group, names in metadata["feature_groups"].items():
            values = np.asarray([extracted[name] for name in names], dtype=np.float64)
            feature_summary[group] = {
                "feature_count": int(values.size),
                "mean": float(np.mean(values)),
                "mean_absolute": float(np.mean(np.abs(values))),
            }

    warning = None
    size_ratio = min(source_width, source_height) / crop_size
    if size_ratio >= 2.0:
        warning = (
            "This image is much higher resolution than the model crop; "
            "its original resolution differs from the training input."
        )
    images, radial, evidence_stats, radial_reference_available = (
        _diagnostic_images(crop_rgb, dataset_id)
    )
    images["model_input"] = _rgb_png_base64(crop_rgb)
    image_format, jpeg_quality = _jpeg_quality_estimate(Path(image_path))
    reliability = _reliability_assessment(
        dataset_id,
        source_width,
        source_height,
        crop_size,
        jpeg_quality,
        float(patch_analysis["std_fake_probability"]),
        image_domain,
        verdict_guardrail,
    )
    if dataset_id in DATASETS:
        profile = DATASETS[dataset_id]
        if profile.inference_mode == "whole_image_area_downscale":
            region_description = (
                f"Whole image area-downscaled to {crop_size}x{crop_size} "
                f"from {source_width}x{source_height}."
            )
            region_mode = "whole_image_area_downscale"
        else:
            region_description = (
                f"Center crop {crop_size}x{crop_size} of "
                f"{source_width}x{source_height} image."
            )
            region_mode = "center_crop"
    else:
        region_description = (
            f"Center crop {crop_size}x{crop_size} of "
            f"{source_width}x{source_height} image."
        )
        region_mode = "center_crop"

    crop_bounds = None
    if region_mode == "center_crop":
        crop_bounds = {
            "x": (source_width - crop_size) // 2,
            "y": (source_height - crop_size) // 2,
            "width": crop_size,
            "height": crop_size,
        }
    group_scores = metadata.get("feature_group_permutation_importance", [])
    if not isinstance(group_scores, list):
        group_scores = []
    image_info = {
        "file_name": Path(image_path).name,
        "original_resolution": {
            "width": source_width,
            "height": source_height,
        },
        "format": image_format or Path(image_path).suffix.lstrip(".").upper(),
        "size_bytes": Path(image_path).stat().st_size,
        "jpeg_quality_estimate": jpeg_quality,
    }
    return {
        # "label" remains a string for older API consumers.
        "label": label,
        "verdict_state": verdict_state,
        "verdict": verdict,
        "verdict_guardrail": verdict_guardrail,
        "probability": fake_probability,
        "fake_probability": fake_probability,
        "score_interpretation": (
            "unvalidated_model_score"
            if verdict_guardrail is not None
            else "estimated_probability"
        ),
        "confidence": confidence,
        "decision_threshold": decision_threshold,
        "thresholds": all_thresholds,
        "inconclusive_margin": INCONCLUSIVE_MARGIN,
        "sensitivity": sensitivity,
        "dataset_id": dataset_id,
        "model": metadata.get("best_model", "unknown"),
        "model_type": metadata.get("model_type", "classical_ml"),
        "profile": DATASETS[dataset_id].profile if dataset_id in DATASETS else dataset_id,
        "input_method": (
            "CNN RGB pixels"
            if metadata.get("model_type") == "pytorch_cnn"
            else "handcrafted DIP feature vector"
        ),
        "source_size": {"width": source_width, "height": source_height},
        "image_info": image_info,
        "analysis_region": {
            "mode": region_mode,
            "description": region_description,
            "model_input_size": {"width": crop_size, "height": crop_size},
            "crop_bounds": crop_bounds,
        },
        "model_crop_size": crop_size,
        "resolution_warning": warning,
        "reliability": reliability,
        "patch_analysis": patch_analysis,
        "model_performance": _model_performance(dataset_id),
        "feature_summary": feature_summary,
        "feature_group_scores": group_scores,
        "evidence_stats": evidence_stats,
        "radial_reference_available": radial_reference_available,
        "radial_power": radial.tolist(),
        "disclaimer": (
            "Statistical estimate from image signal analysis, not proof of authenticity."
        ),
        "images": images,
    }
