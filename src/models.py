"""Classical machine-learning pipelines for DIP feature vectors.

Every estimator is wrapped with a StandardScaler so train and inference use
the same fitted preprocessing. A stratified three-way split isolates model
tuning, validation-based model selection, and final test metrics.
"""

import importlib.util
import logging
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import precision_recall_curve

from config import RANDOM_SEED

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSplit:
    """Train/validation/test partitions with integer labels (real=0, fake=1)."""

    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_validation: np.ndarray
    y_test: np.ndarray


@dataclass
class ModelSearchResult:
    """Tuning and validation outcome for one model family."""

    name: str
    estimator: Pipeline
    best_params: Dict[str, object]
    cross_validation_auc: float
    validation_auc: float
    validation_accuracy: float


def encode_labels(labels: Iterable[object]) -> np.ndarray:
    """Encode semantic labels as 0=real and 1=fake, rejecting unknown values."""
    encoded = []
    for label in labels:
        normalized = str(label).strip().lower()
        if normalized in ("real", "0"):
            encoded.append(0)
        elif normalized in ("fake", "1"):
            encoded.append(1)
        else:
            raise ValueError(f"Unsupported binary image label: {label!r}")
    result = np.asarray(encoded, dtype=np.int64)
    if result.size == 0 or set(np.unique(result)) != {0, 1}:
        raise ValueError("Both real and fake labels must be present.")
    return result


def stratified_train_validation_test_split(
    X: pd.DataFrame,
    labels: Iterable[object],
    seed: int = RANDOM_SEED,
    test_fraction: float = 0.15,
    validation_fraction: float = 0.15,
) -> DatasetSplit:
    """Create reproducible, stratified partitions and guard small class counts."""
    if not 0 < test_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Test and validation fractions must be between 0 and 1.")
    if test_fraction + validation_fraction >= 1:
        raise ValueError("Test and validation fractions must sum to less than 1.")
    y = encode_labels(labels)
    if len(X) != len(y):
        raise ValueError("Feature rows and labels must have equal lengths.")
    counts = np.bincount(y, minlength=2)
    if int(counts.min()) < 9:
        raise ValueError(
            "At least 9 images per class are needed for stratified train, "
            "validation, test, and 3-fold tuning."
        )

    X_train_validation, X_test, y_train_validation, y_test = train_test_split(
        X,
        y,
        test_size=test_fraction,
        random_state=seed,
        stratify=y,
    )
    validation_share = validation_fraction / (1.0 - test_fraction)
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_validation,
        y_train_validation,
        test_size=validation_share,
        random_state=seed,
        stratify=y_train_validation,
    )
    return DatasetSplit(
        X_train=X_train,
        X_validation=X_validation,
        X_test=X_test,
        y_train=np.asarray(y_train),
        y_validation=np.asarray(y_validation),
        y_test=np.asarray(y_test),
    )


def available_model_names(include_xgboost: bool = True) -> Tuple[str, ...]:
    """Return supported classical models and XGBoost when installed."""
    names = (
        "svm",
        "random_forest",
        "logistic_regression",
        "gradient_boosting",
    )
    if include_xgboost and importlib.util.find_spec("xgboost") is not None:
        return names + ("xgboost",)
    return names


def create_model_pipeline(
    model_name: str,
    random_state: int = RANDOM_SEED,
    parameters: Optional[Dict[str, object]] = None,
) -> Pipeline:
    """Build a named scaler-plus-classifier pipeline."""
    parameters = parameters or {}
    if model_name == "svm":
        classifier = SVC(
            kernel="rbf",
            random_state=random_state,
            **parameters,
        )
    elif model_name == "random_forest":
        defaults = {"n_estimators": 150, "n_jobs": -1}
        defaults.update(parameters)
        classifier = RandomForestClassifier(
            random_state=random_state,
            **defaults,
        )
    elif model_name == "logistic_regression":
        classifier = LogisticRegression(
            max_iter=2_000,
            random_state=random_state,
            **parameters,
        )
    elif model_name == "gradient_boosting":
        classifier = GradientBoostingClassifier(
            random_state=random_state,
            **parameters,
        )
    elif model_name == "xgboost":
        if importlib.util.find_spec("xgboost") is None:
            raise ValueError("XGBoost is not installed.")
        from xgboost import XGBClassifier

        classifier = XGBClassifier(
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=1,
            **parameters,
        )
    else:
        choices = ", ".join(available_model_names())
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {choices}.")

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", classifier),
        ]
    )


def positive_class_scores(estimator: object, X: object) -> np.ndarray:
    """Return fake-class probabilities or decision scores for binary evaluation."""
    classes = np.asarray(getattr(estimator, "classes_", [0, 1]))
    positive_indices = np.flatnonzero(classes == 1)
    if positive_indices.size != 1:
        raise ValueError("Estimator must expose exactly one positive class labeled 1.")
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X))[:, int(positive_indices[0])]
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype=np.float64)
        return scores if int(positive_indices[0]) == 1 else -scores
    raise TypeError("Estimator must provide predict_proba or decision_function.")


def select_fbeta_threshold(
    labels: Iterable[object],
    fake_scores: Iterable[float],
    beta: float = 2.0,
) -> float:
    """Choose a validation cutoff that favors fake recall over precision."""
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be a finite positive number.")
    y_true = encode_labels(labels)
    scores = np.asarray(list(fake_scores), dtype=np.float64)
    if scores.ndim != 1 or scores.size != y_true.size:
        raise ValueError("Fake scores and labels must be one-dimensional and equal in length.")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Fake scores must be finite probabilities between 0 and 1.")

    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    beta_squared = beta**2
    denominator = beta_squared * precision[:-1] + recall[:-1]
    fbeta_scores = np.divide(
        (1 + beta_squared) * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[int(np.argmax(fbeta_scores))])


def select_recall_threshold(
    labels: Iterable[object],
    fake_scores: Iterable[float],
    target_recall: float = 0.99,
) -> float:
    """Choose the highest validation cutoff that meets a fake-recall target."""
    if not np.isfinite(target_recall) or not 0 < target_recall <= 1:
        raise ValueError("target_recall must be finite and in (0, 1].")
    y_true = encode_labels(labels)
    scores = np.asarray(list(fake_scores), dtype=np.float64)
    if scores.ndim != 1 or scores.size != y_true.size:
        raise ValueError("Fake scores and labels must be one-dimensional and equal in length.")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Fake scores must be finite probabilities between 0 and 1.")

    _, recall, thresholds = precision_recall_curve(y_true, scores)
    eligible = np.flatnonzero(recall[:-1] >= target_recall)
    if eligible.size == 0:
        return 0.0
    return float(thresholds[int(eligible[-1])])


def calibrate_probability_model(estimator: Pipeline, model_name: str) -> object:
    """Calibrate SVM scores to probabilities while leaving native models unchanged."""
    if model_name == "svm":
        return CalibratedClassifierCV(
            estimator=estimator,
            method="sigmoid",
            cv=3,
        )
    return estimator


def model_parameter_grids() -> Dict[str, Dict[str, list]]:
    """Return bounded GridSearchCV grids for supported model families."""
    grids: Dict[str, Dict[str, list]] = {
        "svm": {
            "classifier__C": [1.0, 10.0],
            "classifier__gamma": ["scale", "auto"],
        },
        "random_forest": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_features": ["sqrt"],
        },
        "logistic_regression": {
            "classifier__C": [0.1, 1.0, 10.0],
        },
        "gradient_boosting": {
            "classifier__n_estimators": [100],
            "classifier__learning_rate": [0.1],
        },
    }
    if "xgboost" in available_model_names():
        grids["xgboost"] = {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [3, 5],
            "classifier__learning_rate": [0.05, 0.1],
        }
    return grids


def tune_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_validation: pd.DataFrame,
    y_validation: np.ndarray,
    seed: int = RANDOM_SEED,
    cv_folds: int = 3,
    search_jobs: int = 1,
) -> Dict[str, ModelSearchResult]:
    """Tune model grids on training data and rank them on held-out validation."""
    class_counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=2)
    if int(class_counts.min()) < cv_folds:
        raise ValueError(
            f"Each training class needs at least {cv_folds} examples for CV."
        )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    results: Dict[str, ModelSearchResult] = {}
    for model_name, parameter_grid in model_parameter_grids().items():
        LOGGER.info("Tuning %s", model_name)
        search = GridSearchCV(
            estimator=create_model_pipeline(model_name, random_state=seed),
            param_grid=parameter_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=search_jobs,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        estimator = search.best_estimator_
        probabilities = positive_class_scores(estimator, X_validation)
        from sklearn.metrics import accuracy_score, roc_auc_score

        results[model_name] = ModelSearchResult(
            name=model_name,
            estimator=estimator,
            best_params=dict(search.best_params_),
            cross_validation_auc=float(search.best_score_),
            validation_auc=float(roc_auc_score(y_validation, probabilities)),
            validation_accuracy=float(
                accuracy_score(y_validation, estimator.predict(X_validation))
            ),
        )
    return results


def select_best_model(
    results: Dict[str, ModelSearchResult],
) -> ModelSearchResult:
    """Choose the candidate with the highest validation ROC-AUC."""
    if not results:
        raise ValueError("At least one tuned model result is required.")
    return max(results.values(), key=lambda result: result.validation_auc)
