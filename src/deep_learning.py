"""CPU-friendly CIFAKE CNN training and validation utilities."""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    DEFAULT_SENSITIVITY,
    DEFAULT_SUBSET_PER_CLASS,
    MODELS_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
)
from src.dataset import ImageRecord, load_dataset
from src.features.extractor import extract_all_features, extract_feature_groups
from src.models import select_fbeta_threshold, select_recall_threshold
from src.preprocessing import preprocess_image

LOGGER = logging.getLogger(__name__)


class CIFakeCNN(nn.Module):
    """Small convolutional classifier for 32×32 CIFAKE RGB crops."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.1),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def _load_image_arrays(
    records: Sequence[ImageRecord],
    crop_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load RGB center crops as uint8 arrays and encode real/fake as 0/1."""
    images: List[np.ndarray] = []
    labels: List[int] = []
    for record in records:
        image = preprocess_image(record.path, crop_size=crop_size)
        if image is None:
            continue
        images.append(image)
        if record.label == "real":
            labels.append(0)
        elif record.label == "fake":
            labels.append(1)
        else:
            raise ValueError(f"Unsupported image label: {record.label!r}")
    if not images or set(labels) != {0, 1}:
        raise ValueError("Both classes need readable images for CNN training.")
    return np.stack(images), np.asarray(labels, dtype=np.int64)


def _predict_fake_probabilities(
    model: CIFakeCNN,
    images: torch.Tensor,
    batch_size: int,
) -> np.ndarray:
    """Return fake-class probabilities without retaining autograd state."""
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size].float().div_(255.0)
            logits = model(batch)
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
    return np.asarray(probabilities, dtype=np.float64)


def _validation_loss(
    model: CIFakeCNN,
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
) -> float:
    model.eval()
    total_loss = 0.0
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size].float().div_(255.0)
            targets = labels[start : start + batch_size]
            loss = nn.functional.cross_entropy(model(batch), targets)
            total_loss += float(loss.item()) * len(targets)
    return total_loss / len(images)


def _probability_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> Dict[str, object]:
    """Build the same test-metric schema used by the classical pipeline."""
    predictions = (probabilities >= threshold).astype(np.int64)
    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        labels,
        probabilities,
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=[0, 1],
        ).tolist(),
        "confusion_matrix_labels": ["real", "fake"],
        "roc_curve": {
            "false_positive_rate": false_positive_rate.tolist(),
            "true_positive_rate": true_positive_rate.tolist(),
            "thresholds": [
                float(value) if np.isfinite(value) else None
                for value in thresholds
            ],
        },
        "sample_count": int(labels.size),
        "decision_threshold": float(threshold),
    }


def train_cifake_cnn(
    dataset_root: Optional[Path] = None,
    subset_per_class: int = DEFAULT_SUBSET_PER_CLASS,
    full_dataset: bool = False,
    epochs: int = 8,
    batch_size: int = 128,
    seed: int = RANDOM_SEED,
) -> Dict[str, object]:
    """Train a CPU CNN on CIFAKE train data and evaluate on its official test set."""
    if epochs < 1:
        raise ValueError("epochs must be positive.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if not full_dataset and subset_per_class < 1:
        raise ValueError("subset_per_class must be positive.")

    torch.manual_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    train_records = load_dataset(
        "cifake",
        dataset_root=dataset_root,
        subset_per_class=subset_per_class,
        full_dataset=full_dataset,
        seed=seed,
        split="train",
    )
    test_records = load_dataset(
        "cifake",
        dataset_root=dataset_root,
        subset_per_class=None,
        full_dataset=True,
        seed=seed,
        split="test",
    )
    train_images, train_labels = _load_image_arrays(train_records, crop_size=32)
    test_images, test_labels = _load_image_arrays(test_records, crop_size=32)

    training_indices, validation_indices = train_test_split(
        np.arange(len(train_labels)),
        test_size=0.15,
        random_state=seed,
        stratify=train_labels,
    )
    train_tensor = torch.from_numpy(train_images).permute(0, 3, 1, 2).contiguous()
    labels_tensor = torch.from_numpy(train_labels)
    validation_tensor = train_tensor[validation_indices]
    validation_labels = labels_tensor[validation_indices]
    training_data = TensorDataset(
        train_tensor[training_indices],
        labels_tensor[training_indices],
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        training_data,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    model = CIFakeCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss = float("inf")
    best_state: Dict[str, torch.Tensor] = {}
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for batch_images, batch_labels in train_loader:
            batch_images = batch_images.float().div_(255.0)
            flipped = torch.rand(len(batch_images)) < 0.5
            batch_images[flipped] = batch_images[flipped].flip(dims=(3,))
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(batch_images), batch_labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_labels)
            seen += len(batch_labels)

        validation_loss = _validation_loss(
            model,
            validation_tensor,
            validation_labels,
            batch_size,
        )
        LOGGER.info(
            "CIFAKE CNN epoch %d/%d: train_loss=%.4f validation_loss=%.4f",
            epoch,
            epochs,
            running_loss / seen,
            validation_loss,
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }

    if not best_state:
        raise RuntimeError("CNN training finished without a valid model state.")
    model.load_state_dict(best_state)
    validation_probabilities = _predict_fake_probabilities(
        model,
        validation_tensor,
        batch_size,
    )
    balanced_threshold = select_fbeta_threshold(
        train_labels[validation_indices],
        validation_probabilities,
        beta=2.0,
    )
    high_recall_threshold = select_recall_threshold(
        train_labels[validation_indices],
        validation_probabilities,
        target_recall=0.99,
    )
    test_tensor = torch.from_numpy(test_images).permute(0, 3, 1, 2).contiguous()
    test_probabilities = _predict_fake_probabilities(model, test_tensor, batch_size)
    validation_metrics = _probability_metrics(
        train_labels[validation_indices],
        validation_probabilities,
        high_recall_threshold,
    )
    balanced_validation_metrics = _probability_metrics(
        train_labels[validation_indices],
        validation_probabilities,
        balanced_threshold,
    )
    test_metrics = _probability_metrics(
        test_labels,
        test_probabilities,
        high_recall_threshold,
    )
    balanced_test_metrics = _probability_metrics(
        test_labels,
        test_probabilities,
        balanced_threshold,
    )

    sample_crop = preprocess_image(train_records[0].path, crop_size=32)
    if sample_crop is None:
        raise RuntimeError("Could not read the first CIFAKE training image.")
    feature_groups = extract_feature_groups(sample_crop)
    model_dir = MODELS_DIR / "cifake"
    result_dir = RESULTS_DIR / "cifake"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "cifake_deep_learning_baseline.pt"
    torch.save(best_state, model_path)

    metadata = {
        "dataset_id": "cifake",
        "model_type": "pytorch_cnn",
        "model_role": "deep learning baseline",
        "best_model": "CIFAKE CNN",
        "model_path": str(model_path.resolve()),
        "crop_size": 32,
        "feature_columns": list(extract_all_features(sample_crop)),
        "feature_groups": {
            group: list(values) for group, values in feature_groups.items()
        },
        "label_mapping": {"real": 0, "fake": 1},
        "decision_threshold": high_recall_threshold,
        "thresholds": {
            "high_recall": high_recall_threshold,
            "balanced": balanced_threshold,
        },
        "default_sensitivity": DEFAULT_SENSITIVITY,
        "threshold_objective": "99% target fake recall on validation",
        "balanced_threshold_objective": "validation F2 score",
        "training_split": "official CIFAKE train folders",
        "evaluation_split": "official CIFAKE test folders",
        "training_sample_count": int(len(training_indices)),
        "training_pool_sample_count": int(len(train_labels)),
        "validation_sample_count": int(len(validation_indices)),
    }
    with (model_dir / "deep_learning_metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=2)

    result: Dict[str, object] = {
        "dataset_id": "cifake",
        "model_role": "deep learning baseline",
        "best_model": "CIFAKE CNN",
        "model_type": "pytorch_cnn",
        "device": "cpu",
        "crop_size": 32,
        "training_sample_count": int(len(training_indices)),
        "training_pool_sample_count": int(len(train_labels)),
        "validation_sample_count": int(len(validation_indices)),
        "test_sample_count": int(len(test_labels)),
        "epochs": epochs,
        "decision_threshold": high_recall_threshold,
        "thresholds": {
            "high_recall": high_recall_threshold,
            "balanced": balanced_threshold,
        },
        "default_sensitivity": DEFAULT_SENSITIVITY,
        "threshold_objective": "99% target fake recall on validation",
        "balanced_threshold_objective": "validation F2 score",
        "validation": validation_metrics,
        "validation_balanced": balanced_validation_metrics,
        "test": test_metrics,
        "test_balanced": balanced_test_metrics,
        "model_path": str(model_path.resolve()),
    }
    with (result_dir / "deep_learning_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(result, file, indent=2, allow_nan=False)
    return result


def load_cifake_cnn(model_path: Path) -> CIFakeCNN:
    """Load a saved CIFAKE CNN state dictionary on CPU."""
    model = CIFakeCNN()
    state = torch.load(Path(model_path), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_cifake_fake_probability(
    model: CIFakeCNN,
    crop_rgb: np.ndarray,
) -> float:
    """Return the CIFAKE CNN's fake-class probability for one RGB crop."""
    if crop_rgb.ndim != 3 or crop_rgb.shape != (32, 32, 3):
        raise ValueError("CIFAKE CNN input must be an RGB 32x32 crop.")
    image = torch.from_numpy(crop_rgb).permute(2, 0, 1).unsqueeze(0)
    return float(_predict_fake_probabilities(model, image, batch_size=1)[0])
