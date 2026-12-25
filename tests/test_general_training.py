"""Tests for general profile generator-held-out training splits."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import ImageRecord
from src.general_training import (
    _add_false_positive_rate,
    _generators,
    _generator_holdout_indices,
    _select_balanced_threshold,
    _select_general_features,
    _stratified_train_validation_split,
)


class GeneralTrainingSplitTests(unittest.TestCase):
    def test_general_training_uses_only_selected_texture_and_edge_features(self) -> None:
        features = pd.DataFrame(
            {
                "texture_a": [1.0, 2.0],
                "fft_a": [3.0, 4.0],
                "edge_a": [5.0, 6.0],
            }
        )
        groups = {
            "texture": ["texture_a"],
            "fft": ["fft_a"],
            "edge": ["edge_a"],
        }

        selected = _select_general_features(features, groups)

        self.assertEqual(list(selected.columns), ["texture_a", "edge_a"])
        pd.testing.assert_frame_equal(
            selected,
            features[["texture_a", "edge_a"]],
        )

    def test_false_positive_rate_is_reported_for_real_class(self) -> None:
        metrics = {"confusion_matrix": [[90, 10], [20, 80]]}

        _add_false_positive_rate(metrics)

        self.assertEqual(metrics["false_positive_rate"], 0.1)

    def test_unknown_generator_does_not_create_fake_leave_one_out_folds(self) -> None:
        records = [
            ImageRecord(Path("real.jpg"), "real", "MS_COCO"),
            ImageRecord(Path("fake.jpg"), "fake", "unknown"),
        ]

        self.assertEqual(_generators(records), [])

    def test_balanced_threshold_does_not_optimize_recall_at_real_class_expense(self) -> None:
        labels = np.asarray([0] * 10 + [1] * 10)
        scores = np.asarray(
            [
                0.05, 0.10, 0.15, 0.20, 0.25,
                0.30, 0.35, 0.40, 0.45, 0.80,
                0.20, 0.40, 0.50, 0.60, 0.65,
                0.70, 0.75, 0.80, 0.90, 0.95,
            ]
        )

        threshold = _select_balanced_threshold(labels, scores)
        predicted_fake = scores >= threshold
        false_positive_rate = np.mean(predicted_fake[:10])
        fake_recall = np.mean(predicted_fake[10:])

        self.assertEqual(threshold, 0.5)
        self.assertEqual(false_positive_rate, 0.1)
        self.assertEqual(fake_recall, 0.8)

    def test_generator_holdout_keeps_test_real_images_out_of_training(self) -> None:
        labels = ["fake", "fake", "fake", "real", "real", "real", "real"]
        records = [
            ImageRecord(
                path=Path(f"fake-{index}.jpg"),
                label="fake",
                generator=generator,
            )
            for index, generator in enumerate(
                ["DALLE3", "DALLE3", "SDXL"]
            )
        ] + [
            ImageRecord(
                path=Path(f"real-{index}.jpg"),
                label="real",
                generator="MS_COCO",
            )
            for index in range(4)
        ]

        train_indices, test_indices = _generator_holdout_indices(
            labels,
            records,
            "DALLE3",
        )

        self.assertEqual(set(test_indices), {0, 1, 3, 4})
        self.assertFalse(set(train_indices) & set(test_indices))
        self.assertEqual(set(train_indices), {2, 5, 6})

    def test_stratified_split_encodes_string_labels_and_keeps_both_classes(self) -> None:
        labels = np.asarray(["real"] * 20 + ["fake"] * 20)
        features = pd.DataFrame(
            {
                "signal": np.arange(len(labels), dtype=np.float64),
            }
        )

        train_x, train_y, validation_x, validation_y = (
            _stratified_train_validation_split(features, labels)
        )

        self.assertEqual(len(train_x), len(train_y))
        self.assertEqual(len(validation_x), len(validation_y))
        np.testing.assert_array_equal(np.unique(train_y), [0, 1])
        np.testing.assert_array_equal(np.unique(validation_y), [0, 1])
        self.assertEqual(len(validation_x), 10)


if __name__ == "__main__":
    unittest.main()
