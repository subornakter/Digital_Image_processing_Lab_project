"""Feature caching, model evaluation, and two-dataset DIP experiments.

The same grouped DIP features and fixed-seed evaluation functions are used
across datasets. Per-image feature extraction is parallelized and cached by
dataset contents and crop size, while classical models and split seeds remain
identical wherever a comparison requires a fair baseline.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from config import (
    COMMON_CROP_SIZE,
    DEFAULT_SENSITIVITY,
    DEFAULT_SUBSET_PER_CLASS,
    FEATURES_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    RESOLUTION_STUDY_SIZES,
    RESULTS_DIR,
    get_dataset_config,
)
from src.dataset import ImageRecord, load_dataset, summarize_dataset
from src.evaluate import evaluate_classifier, save_metrics
from src.features.extractor import (
    extract_feature_groups,
    flatten_feature_groups,
)
from src.features._utils import to_gray_float
from src.features.frequency import radial_power_spectrum
from src.models import (
    ModelSearchResult,
    calibrate_probability_model,
    create_model_pipeline,
    encode_labels,
    positive_class_scores,
    select_best_model,
    select_fbeta_threshold,
    select_recall_threshold,
    stratified_train_validation_test_split,
    tune_models,
)
from src.preprocessing import (
    preprocess_biggan_image,
    preprocess_general_image,
    preprocess_image,
)

LOGGER = logging.getLogger(__name__)


def _cache_path(
    dataset_id: str,
    records: Sequence[ImageRecord],
    crop_size: int,
    reencode_jpeg_quality: Optional[int] = None,
    real_mode: Optional[str] = None,
) -> Path:
    """Build a cache path tied to sources and every profile preprocessing choice."""
    digest = hashlib.sha256()
    digest.update(f"{dataset_id}:{crop_size}".encode("utf-8"))
    if dataset_id == "biggan":
        mode = real_mode or "crop"
        quality = 90 if reencode_jpeg_quality is None else reencode_jpeg_quality
        digest.update(f":real-mode={mode}:jpeg={quality}".encode("utf-8"))
        name_prefix = f"{mode}-jpeg{quality}-crop-{crop_size}-"
    elif dataset_id == "general":
        quality = 90 if reencode_jpeg_quality is None else reencode_jpeg_quality
        digest.update(f":general-native-crop:jpeg={quality}".encode("utf-8"))
        name_prefix = f"general-native-crop-jpeg{quality}-crop-{crop_size}-"
    else:
        name_prefix = f"crop-{crop_size}-"
    if dataset_id != "biggan" and reencode_jpeg_quality is not None:
        digest.update(f":jpeg={reencode_jpeg_quality}".encode("utf-8"))
    for record in records:
        stat = record.path.stat()
        digest.update(
            f"{record.label}:{record.path.resolve()}:{stat.st_size}:"
            f"{stat.st_mtime_ns}".encode("utf-8")
        )
    if (
        dataset_id not in {"biggan", "general"}
        and reencode_jpeg_quality is not None
    ):
        name_prefix = f"crop-{crop_size}-jpeg-{reencode_jpeg_quality}-"
    cache_name = f"{name_prefix}{digest.hexdigest()[:16]}.joblib"
    return FEATURES_DIR / dataset_id / cache_name


def _extract_record_features(
    record: ImageRecord,
    crop_size: int,
    dataset_id: str,
    reencode_jpeg_quality: Optional[int] = None,
    real_mode: str = "crop",
) -> Optional[Tuple[str, Dict[str, float], Dict[str, Tuple[str, ...]]]]:
    """Extract grouped features for one record, skipping corrupt or undersized data."""
    if dataset_id == "biggan":
        processed = preprocess_biggan_image(
            record.path,
            record.label,
            real_mode=real_mode,
            crop_size=crop_size,
            jpeg_quality=(
                90 if reencode_jpeg_quality is None else reencode_jpeg_quality
            ),
        )
        image = processed.image if processed is not None else None
    elif dataset_id == "general":
        processed = preprocess_general_image(
            record.path,
            crop_size=crop_size,
            jpeg_quality=(
                90 if reencode_jpeg_quality is None else reencode_jpeg_quality
            ),
        )
        image = processed.image if processed is not None else None
    else:
        image = preprocess_image(
            record.path,
            crop_size=crop_size,
            reencode_jpeg_quality=reencode_jpeg_quality,
        )
    if image is None:
        return None
    groups = extract_feature_groups(image)
    flattened = flatten_feature_groups(groups)
    group_columns = {
        group: tuple(features.keys()) for group, features in groups.items()
    }
    return record.label, flattened, group_columns


def extract_feature_table(
    dataset_id: str,
    records: Sequence[ImageRecord],
    crop_size: int,
    n_jobs: int = -1,
    use_cache: bool = True,
    reencode_jpeg_quality: Optional[int] = None,
    real_mode: str = "crop",
    return_records: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, List[str]]]:
    """Create or load a cached feature table, label array, and group columns."""
    if crop_size < 1:
        raise ValueError("crop_size must be positive.")
    if reencode_jpeg_quality is not None and not 0 <= reencode_jpeg_quality <= 100:
        raise ValueError("JPEG re-encode quality must be between 0 and 100.")
    if real_mode not in {"crop", "downscale"}:
        raise ValueError("real_mode must be 'crop' or 'downscale'.")
    if dataset_id != "biggan" and real_mode != "crop":
        raise ValueError("--real-mode is supported only for BigGAN.")
    if not records:
        raise ValueError("At least one image record is required.")
    if dataset_id == "biggan" and reencode_jpeg_quality is None:
        reencode_jpeg_quality = 90
    if dataset_id == "general" and reencode_jpeg_quality is None:
        reencode_jpeg_quality = 90
    cache_file = _cache_path(
        dataset_id,
        records,
        crop_size,
        reencode_jpeg_quality=reencode_jpeg_quality,
        real_mode=real_mode,
    )
    if use_cache and cache_file.is_file():
        cached = joblib.load(cache_file)
        record_paths = cached.get("record_paths")
        if not return_records or record_paths is not None:
            LOGGER.info("Loading cached features from %s", cache_file)
            if return_records:
                record_by_path = {
                    str(record.path.resolve()): record for record in records
                }
                cached_records = [
                    record_by_path[path] for path in record_paths
                ]
                return (
                    cached["features"],
                    cached["labels"],
                    cached["groups"],
                    cached_records,
                )
            return cached["features"], cached["labels"], cached["groups"]

    extracted = Parallel(n_jobs=n_jobs)(
        delayed(_extract_record_features)(
            record,
            crop_size,
            dataset_id,
            reencode_jpeg_quality=reencode_jpeg_quality,
            real_mode=real_mode,
        )
        for record in tqdm(records, desc=f"Extracting {dataset_id} @ {crop_size}px")
    )
    valid_pairs = [
        (record, item)
        for record, item in zip(records, extracted)
        if item is not None
    ]
    valid = [item for _, item in valid_pairs]
    valid_records = [record for record, _ in valid_pairs]
    if not valid:
        raise ValueError(
            f"No readable images at least {crop_size}x{crop_size} were available "
            f"for dataset '{dataset_id}'."
        )
    first_group_columns = valid[0][2]
    for item in valid[1:]:
        if item[2] != first_group_columns:
            raise RuntimeError("Feature schema changed between images.")
    columns = list(valid[0][1].keys())
    features = pd.DataFrame(
        [item[1] for item in valid],
        columns=columns,
        dtype=np.float64,
    )
    labels = np.asarray([item[0] for item in valid], dtype=str)
    groups = {
        group: list(feature_names)
        for group, feature_names in first_group_columns.items()
    }

    if use_cache:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "features": features,
                "labels": labels,
                "groups": groups,
                "record_paths": [
                    str(record.path.resolve()) for record in valid_records
                ],
            },
            cache_file,
            compress=3,
        )
        LOGGER.info("Cached %d rows at %s", len(features), cache_file)
    if return_records:
        return features, labels, groups, valid_records
    return features, labels, groups


def _fit_and_score(
    features: pd.DataFrame,
    labels: Iterable[object],
    model_name: str,
    seed: int,
) -> Dict[str, object]:
    """Fit one fixed model and report its stratified held-out test performance."""
    split = stratified_train_validation_test_split(
        features,
        labels,
        seed=seed,
    )
    X_train = pd.concat(
        [split.X_train, split.X_validation],
        axis=0,
        ignore_index=True,
    )
    y_train = np.concatenate([split.y_train, split.y_validation])
    model = create_model_pipeline(model_name, random_state=seed)
    model.fit(X_train, y_train)
    return evaluate_classifier(model, split.X_test, split.y_test)


def _write_feature_importance(
    estimator: object,
    feature_names: Sequence[str],
    output_path: Path,
) -> None:
    """Save Random Forest feature importances from the tuned training estimator."""
    classifier = estimator.named_steps["classifier"]
    importances = getattr(classifier, "feature_importances_", None)
    if importances is None:
        raise TypeError("Random Forest estimator must expose feature_importances_.")
    table = pd.DataFrame(
        {"feature": feature_names, "importance": np.asarray(importances)}
    ).sort_values("importance", ascending=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_path, index=False)


def _groupwise_permutation_importance(
    estimator: object,
    validation_features: pd.DataFrame,
    validation_labels: np.ndarray,
    feature_groups: Mapping[str, Sequence[str]],
    seed: int = RANDOM_SEED,
    repeats: int = 5,
) -> List[Dict[str, object]]:
    """Measure validation ROC-AUC drops when each feature group is shuffled."""
    labels = np.asarray(validation_labels)
    if validation_features.empty or np.unique(labels).size != 2:
        return []
    baseline_auc = float(
        roc_auc_score(
            labels,
            positive_class_scores(estimator, validation_features),
        )
    )
    rng = np.random.default_rng(seed)
    importance = []
    for group, group_features in feature_groups.items():
        columns = [
            name for name in group_features if name in validation_features.columns
        ]
        if not columns:
            continue
        auc_drops = []
        for _ in range(repeats):
            shuffled_rows = rng.permutation(len(validation_features))
            permuted = validation_features.copy()
            permuted.loc[:, columns] = validation_features.iloc[
                shuffled_rows
            ][columns].to_numpy()
            permuted_auc = float(
                roc_auc_score(
                    labels,
                    positive_class_scores(estimator, permuted),
                )
            )
            auc_drops.append(baseline_auc - permuted_auc)
        importance.append(
            {
                "group": str(group),
                "score": float(np.mean(auc_drops)),
                "score_std": float(np.std(auc_drops)),
                "baseline_roc_auc": baseline_auc,
                "permuted_roc_auc_mean": float(
                    baseline_auc - np.mean(auc_drops)
                ),
                "method": "validation_group_permutation_roc_auc",
                "repeats": repeats,
                "validation_sample_count": int(len(validation_features)),
            }
        )
    return sorted(importance, key=lambda item: float(item["score"]), reverse=True)


def _search_results_table(
    results: Mapping[str, ModelSearchResult],
) -> pd.DataFrame:
    """Convert model grid-search outcomes to a compact comparison table."""
    return pd.DataFrame(
        [
            {
                "model": result.name,
                "cross_validation_roc_auc": result.cross_validation_auc,
                "validation_roc_auc": result.validation_auc,
                "validation_accuracy": result.validation_accuracy,
                "best_parameters": json.dumps(result.best_params, sort_keys=True),
            }
            for result in results.values()
        ]
    ).sort_values("validation_roc_auc", ascending=False)


def _write_training_spectral_reference(
    dataset_id: str,
    records: Sequence[ImageRecord],
    crop_size: int,
    reencode_jpeg_quality: Optional[int],
    max_per_class: int = 100,
    real_mode: str = "crop",
    output_path: Optional[Path] = None,
) -> None:
    """Save class-average radial spectra for the active training profile."""
    rows = []
    for label in ("real", "fake"):
        curves = []
        candidates = [record for record in records if record.label == label]
        for record in candidates[:max_per_class]:
            if dataset_id == "biggan":
                processed = preprocess_biggan_image(
                    record.path,
                    record.label,
                    real_mode=real_mode,
                    crop_size=crop_size,
                    jpeg_quality=(
                        90
                        if reencode_jpeg_quality is None
                        else reencode_jpeg_quality
                    ),
                )
                crop = processed.image if processed is not None else None
            else:
                crop = preprocess_image(
                    record.path,
                    crop_size=crop_size,
                    reencode_jpeg_quality=reencode_jpeg_quality,
                )
            if crop is not None:
                curves.append(radial_power_spectrum(to_gray_float(crop), bins=32))
        if not curves:
            raise ValueError(
                f"No usable {label} images for training spectral reference."
            )
        values = np.asarray(curves, dtype=np.float64)
        radii = np.linspace(0.0, np.sqrt(0.5), values.shape[1])
        rows.extend(
            {
                "dataset": dataset_id,
                "label": label,
                "radial_bin": index,
                "frequency_radius": float(radius),
                "mean_log_power": float(mean),
                "std_log_power": float(std),
                "sample_count": int(len(values)),
            }
            for index, (radius, mean, std) in enumerate(
                zip(radii, values.mean(axis=0), values.std(axis=0))
            )
        )
    destination = (
        Path(output_path)
        if output_path is not None
        else RESULTS_DIR / dataset_id / "spectral_summary.csv"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination, index=False)


def _training_output_paths(
    dataset_id: str,
    real_mode: str,
    jpeg_quality: int,
    set_active: bool,
) -> Tuple[Path, Path, Path]:
    """Return model, metrics, and auxiliary artifact paths for one training run."""
    result_root = RESULTS_DIR / dataset_id
    if dataset_id != "biggan":
        if set_active:
            raise ValueError("--set-active is supported only for BigGAN.")
        return (
            MODELS_DIR / dataset_id,
            result_root / "metrics.json",
            result_root,
        )

    variant = f"{real_mode}_jpeg{jpeg_quality}"
    if set_active:
        model_dir = MODELS_DIR / dataset_id
        artifact_dir = result_root
    else:
        model_dir = MODELS_DIR / dataset_id / "variants" / variant
        artifact_dir = result_root / "variants" / variant
    return (
        model_dir,
        result_root / f"metrics_{variant}.json",
        artifact_dir,
    )


def run_dataset_evaluation(
    dataset_id: str,
    records: Sequence[ImageRecord],
    crop_size: int,
    n_jobs: int = -1,
    search_jobs: int = 1,
    seed: int = RANDOM_SEED,
    reencode_jpeg_quality: Optional[int] = None,
    real_mode: str = "crop",
    set_active: bool = False,
) -> Dict[str, object]:
    """Tune classical models, select on validation, and report a final test set."""
    if real_mode not in {"crop", "downscale"}:
        raise ValueError("real_mode must be 'crop' or 'downscale'.")
    if dataset_id != "biggan" and real_mode != "crop":
        raise ValueError("--real-mode is supported only for BigGAN.")
    if dataset_id != "biggan" and set_active:
        raise ValueError("--set-active is supported only for BigGAN.")
    if reencode_jpeg_quality is not None and not 0 <= reencode_jpeg_quality <= 100:
        raise ValueError("JPEG re-encode quality must be between 0 and 100.")
    if dataset_id == "biggan" and reencode_jpeg_quality is None:
        reencode_jpeg_quality = 90

    features, labels, groups = extract_feature_table(
        dataset_id,
        records,
        crop_size,
        n_jobs=n_jobs,
        reencode_jpeg_quality=reencode_jpeg_quality,
        real_mode=real_mode,
    )
    split = stratified_train_validation_test_split(features, labels, seed=seed)
    search_results = tune_models(
        split.X_train,
        split.y_train,
        split.X_validation,
        split.y_validation,
        seed=seed,
        search_jobs=search_jobs,
    )
    best: ModelSearchResult = select_best_model(search_results)
    X_train_validation = pd.concat(
        [split.X_train, split.X_validation],
        axis=0,
        ignore_index=True,
    )
    y_train_validation = np.concatenate(
        [split.y_train, split.y_validation]
    )
    final_parameters = {
        key.removeprefix("classifier__"): value
        for key, value in best.best_params.items()
    }
    threshold_model = calibrate_probability_model(
        create_model_pipeline(
            best.name,
            random_state=seed,
            parameters=final_parameters,
        ),
        best.name,
    )
    threshold_model.fit(split.X_train, split.y_train)
    feature_group_permutation_importance = _groupwise_permutation_importance(
        threshold_model,
        split.X_validation,
        split.y_validation,
        groups,
        seed=seed,
    )
    validation_scores = positive_class_scores(
        threshold_model,
        split.X_validation,
    )
    balanced_threshold = select_fbeta_threshold(
        split.y_validation,
        validation_scores,
        beta=2.0,
    )
    high_recall_threshold = select_recall_threshold(
        split.y_validation,
        validation_scores,
        target_recall=0.99,
    )
    final_model = create_model_pipeline(
        best.name,
        random_state=seed,
        parameters=final_parameters,
    )
    final_model = calibrate_probability_model(final_model, best.name)
    final_model.fit(X_train_validation, y_train_validation)
    test_metrics = evaluate_classifier(
        final_model,
        split.X_test,
        split.y_test,
        decision_threshold=high_recall_threshold,
    )
    balanced_test_metrics = evaluate_classifier(
        final_model,
        split.X_test,
        split.y_test,
        decision_threshold=balanced_threshold,
    )
    selected_validation_metrics = evaluate_classifier(
        threshold_model,
        split.X_validation,
        split.y_validation,
        decision_threshold=high_recall_threshold,
    )
    balanced_validation_metrics = evaluate_classifier(
        threshold_model,
        split.X_validation,
        split.y_validation,
        decision_threshold=balanced_threshold,
    )

    result_dir = RESULTS_DIR / dataset_id
    model_dir, metrics_path, artifact_result_dir = _training_output_paths(
        dataset_id,
        real_mode,
        reencode_jpeg_quality if reencode_jpeg_quality is not None else 90,
        set_active,
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_result_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "best_model.joblib"
    joblib.dump(final_model, model_path, compress=3)
    configured_splits = {
        part
        for record in records
        for part in record.path.parts
        if part in {"train", "valid", "test"}
    }
    training_split = (
        next(iter(configured_splits))
        if len(configured_splits) == 1
        else "provided_records"
    )
    metadata = {
        "dataset_id": dataset_id,
        "model_type": "classical_ml",
        "crop_size": crop_size,
        **({"real_mode": real_mode} if dataset_id == "biggan" else {}),
        "reencode_jpeg_quality": reencode_jpeg_quality,
        "feature_columns": list(features.columns),
        "feature_groups": groups,
        "feature_group_permutation_importance": (
            feature_group_permutation_importance
        ),
        "label_mapping": {"real": 0, "fake": 1},
        "best_model": best.name,
        "decision_threshold": high_recall_threshold,
        "thresholds": {
            "high_recall": high_recall_threshold,
            "balanced": balanced_threshold,
        },
        "default_sensitivity": DEFAULT_SENSITIVITY,
        "threshold_objective": "99% target fake recall on validation",
        "balanced_threshold_objective": "validation F2 score",
        "training_split": training_split,
        "evaluation_split": "stratified holdout from supplied training records",
        "model_path": str(model_path.resolve()),
        "feature_baseline": {
            str(name): float(value)
            for name, value in X_train_validation.median().items()
        },
    }
    with (model_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    _search_results_table(search_results).to_csv(
        artifact_result_dir / "model_comparison.csv",
        index=False,
    )
    random_forest = search_results.get("random_forest")
    if random_forest is not None:
        _write_feature_importance(
            random_forest.estimator,
            list(features.columns),
            artifact_result_dir / "random_forest_feature_importance.csv",
        )

    summary: Dict[str, object] = {
        "dataset_id": dataset_id,
        "crop_size": crop_size,
        **({"real_mode": real_mode} if dataset_id == "biggan" else {}),
        "reencode_jpeg_quality": reencode_jpeg_quality,
        "model_type": "classical_ml",
        "sample_count": len(features),
        "training_sample_count": len(X_train_validation),
        "feature_count": len(features.columns),
        "feature_group_permutation_importance": (
            feature_group_permutation_importance
        ),
        "best_model": best.name,
        "decision_threshold": high_recall_threshold,
        "thresholds": {
            "high_recall": high_recall_threshold,
            "balanced": balanced_threshold,
        },
        "default_sensitivity": DEFAULT_SENSITIVITY,
        "threshold_objective": "99% target fake recall on validation",
        "balanced_threshold_objective": "validation F2 score",
        "training_split": training_split,
        "evaluation_split": "stratified holdout from supplied training records",
        "validation": selected_validation_metrics,
        "validation_balanced": balanced_validation_metrics,
        "test": test_metrics,
        "test_balanced": balanced_test_metrics,
        "model_path": str(model_path.resolve()),
        **(
            {"metrics_path": str(metrics_path.resolve())}
            if dataset_id == "biggan"
            else {}
        ),
    }
    save_metrics(summary, metrics_path)
    _write_training_spectral_reference(
        dataset_id,
        records,
        crop_size,
        reencode_jpeg_quality,
        real_mode=real_mode,
        output_path=artifact_result_dir / "spectral_summary.csv",
    )
    return summary


def _compute_ablation_table(
    dataset_id: str,
    features: pd.DataFrame,
    labels: Iterable[object],
    feature_groups: Mapping[str, Sequence[str]],
    crop_size: int,
    model_name: str = "random_forest",
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Measure a fixed classifier across feature groups without writing output."""
    labels = np.asarray(list(labels))
    group_columns: Dict[str, Sequence[str]] = dict(feature_groups)
    group_columns["all"] = list(features.columns)
    rows = []
    for group_name, columns in group_columns.items():
        metrics = _fit_and_score(
            features.loc[:, list(columns)],
            labels,
            model_name=model_name,
            seed=seed,
        )
        rows.append(
            {
                "dataset": dataset_id,
                "crop_size": crop_size,
                "feature_group": group_name,
                "model": model_name,
                **{
                    key: metrics[key]
                    for key in ("accuracy", "precision", "recall", "f1", "roc_auc")
                },
            }
        )
    return pd.DataFrame(rows)


def run_ablation_experiment(
    dataset_id: str,
    features: pd.DataFrame,
    labels: Iterable[object],
    feature_groups: Mapping[str, Sequence[str]],
    crop_size: int,
    model_name: str = "random_forest",
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Measure a fixed classifier on each DIP group and all groups combined."""
    table = _compute_ablation_table(
        dataset_id,
        features,
        labels,
        feature_groups,
        crop_size,
        model_name=model_name,
        seed=seed,
    )
    result_dir = RESULTS_DIR / dataset_id
    result_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(result_dir / "ablation.csv", index=False)
    return table


def run_resolution_study(
    dataset_id: str,
    records: Sequence[ImageRecord],
    resolutions: Sequence[int] = RESOLUTION_STUDY_SIZES,
    n_jobs: int = -1,
    model_name: str = "random_forest",
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Evaluate every DIP feature group at each non-upscaled crop resolution."""
    rows: List[Dict[str, object]] = []
    for crop_size in resolutions:
        features, labels, groups = extract_feature_table(
            dataset_id,
            records,
            crop_size,
            n_jobs=n_jobs,
        )
        table = _compute_ablation_table(
            dataset_id,
            features,
            labels,
            groups,
            crop_size,
            model_name=model_name,
            seed=seed,
        )
        rows.extend(table.to_dict(orient="records"))
    result = pd.DataFrame(rows)
    comparison_dir = RESULTS_DIR / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(comparison_dir / "resolution_study.csv", index=False)
    return result


def run_cross_dataset_generalization(
    source_and_target: Sequence[Tuple[str, Sequence[ImageRecord]]],
    n_jobs: int = -1,
    model_name: str = "random_forest",
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Train in one domain and test in the other at the common crop size."""
    if len(source_and_target) != 2:
        raise ValueError("Cross-dataset evaluation requires exactly two datasets.")
    tables = {}
    for dataset_id, records in source_and_target:
        tables[dataset_id] = extract_feature_table(
            dataset_id,
            records,
            COMMON_CROP_SIZE,
            n_jobs=n_jobs,
        )

    rows: List[Dict[str, object]] = []
    dataset_ids = [dataset_id for dataset_id, _ in source_and_target]
    for source_id, target_id in (
        (dataset_ids[0], dataset_ids[1]),
        (dataset_ids[1], dataset_ids[0]),
    ):
        source_X, source_labels, _ = tables[source_id]
        target_X, target_labels, _ = tables[target_id]
        shared_columns = [column for column in source_X if column in target_X.columns]
        if len(shared_columns) != len(source_X.columns) or len(shared_columns) != len(
            target_X.columns
        ):
            raise ValueError("Datasets do not share an identical DIP feature schema.")
        source_X = source_X.loc[:, shared_columns]
        target_X = target_X.loc[:, shared_columns]

        source_baseline = _fit_and_score(
            source_X,
            source_labels,
            model_name=model_name,
            seed=seed,
        )
        transfer_model = create_model_pipeline(model_name, random_state=seed)
        transfer_model.fit(source_X, encode_labels(source_labels))
        transfer_metrics = evaluate_classifier(
            transfer_model,
            target_X,
            target_labels,
        )
        drop = float(source_baseline["accuracy"]) - float(
            transfer_metrics["accuracy"]
        )
        rows.append(
            {
                "train_dataset": source_id,
                "test_dataset": target_id,
                "crop_size": COMMON_CROP_SIZE,
                "feature_group": "all",
                "model": model_name,
                "in_domain_accuracy": source_baseline["accuracy"],
                "cross_dataset_accuracy": transfer_metrics["accuracy"],
                "accuracy_drop": drop,
                "accuracy_drop_percentage_points": drop * 100.0,
                "cross_dataset_roc_auc": transfer_metrics["roc_auc"],
            }
        )

    result = pd.DataFrame(rows)
    comparison_dir = RESULTS_DIR / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(comparison_dir / "cross_dataset_generalization.csv", index=False)
    return result


def _load_records(
    dataset_ids: Sequence[str],
    dataset_roots: Optional[Mapping[str, Path]],
    subset_per_class: Optional[int],
    full_dataset: bool,
) -> Dict[str, List[ImageRecord]]:
    """Load balanced records and persist each dataset's source-bias report."""
    records_by_dataset: Dict[str, List[ImageRecord]] = {}
    for dataset_id in dataset_ids:
        root = dataset_roots.get(dataset_id) if dataset_roots else None
        records = load_dataset(
            dataset_id,
            dataset_root=root,
            subset_per_class=subset_per_class,
            full_dataset=full_dataset,
            split="train",
        )
        records_by_dataset[dataset_id] = records
        result_dir = RESULTS_DIR / dataset_id
        result_dir.mkdir(parents=True, exist_ok=True)
        with (result_dir / "source_distribution.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(summarize_dataset(records), file, indent=2)
    return records_by_dataset


def run_all_experiments(
    dataset_ids: Sequence[str] = ("cifake", "highres_faces"),
    dataset_roots: Optional[Mapping[str, Path]] = None,
    subset_per_class: Optional[int] = DEFAULT_SUBSET_PER_CLASS,
    full_dataset: bool = False,
    n_jobs: int = -1,
    search_jobs: int = 1,
) -> Dict[str, object]:
    """Run evaluation, ablation, resolution, and cross-dataset experiments."""
    if len(dataset_ids) != 2 or dataset_ids[0] == dataset_ids[1]:
        raise ValueError("Exactly two distinct registered datasets are required.")
    records_by_dataset = _load_records(
        dataset_ids,
        dataset_roots,
        subset_per_class,
        full_dataset,
    )
    evaluations: Dict[str, object] = {}
    ablations: Dict[str, pd.DataFrame] = {}
    for dataset_id in dataset_ids:
        dataset = get_dataset_config(dataset_id)
        records = records_by_dataset[dataset_id]
        evaluations[dataset_id] = run_dataset_evaluation(
            dataset_id,
            records,
            dataset.image_size,
            n_jobs=n_jobs,
            search_jobs=search_jobs,
        )
        features, labels, groups = extract_feature_table(
            dataset_id,
            records,
            dataset.image_size,
            n_jobs=n_jobs,
        )
        ablations[dataset_id] = run_ablation_experiment(
            dataset_id,
            features,
            labels,
            groups,
            dataset.image_size,
        )

    resolution_dataset_id = dataset_ids[1]
    resolution_results = run_resolution_study(
        resolution_dataset_id,
        records_by_dataset[resolution_dataset_id],
        n_jobs=n_jobs,
    )
    cross_dataset_results = run_cross_dataset_generalization(
        [(dataset_id, records_by_dataset[dataset_id]) for dataset_id in dataset_ids],
        n_jobs=n_jobs,
    )
    return {
        "evaluations": evaluations,
        "ablations": ablations,
        "resolution_study": resolution_results,
        "cross_dataset_generalization": cross_dataset_results,
    }
