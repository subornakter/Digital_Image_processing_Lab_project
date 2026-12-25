"""Focused tests for stratified model selection and score evaluation."""

import unittest

import numpy as np
import pandas as pd

from src.models import (
    available_model_names,
    calibrate_probability_model,
    create_model_pipeline,
    select_fbeta_threshold,
    select_recall_threshold,
    select_best_model,
    stratified_train_validation_test_split,
    tune_models,
)


class ModelPipelineTests(unittest.TestCase):
    """Verify stratification and validation-based classical model tuning."""

    def test_grid_search_returns_validation_ranked_classical_models(self) -> None:
        rng = np.random.default_rng(42)
        labels = np.repeat([0, 1], 30)
        features = pd.DataFrame(rng.normal(size=(60, 5)), columns=list("abcde"))
        features["signal"] = labels * 1.5 + rng.normal(scale=0.2, size=len(labels))

        split = stratified_train_validation_test_split(features, labels, seed=13)
        for partition in (split.y_train, split.y_validation, split.y_test):
            self.assertEqual(set(np.unique(partition)), {0, 1})

        results = tune_models(
            split.X_train,
            split.y_train,
            split.X_validation,
            split.y_validation,
            seed=13,
            search_jobs=1,
        )
        self.assertEqual(set(results), set(available_model_names(False)))
        selected = select_best_model(results)
        self.assertIn(selected.name, results)
        self.assertGreaterEqual(selected.validation_auc, 0.0)
        self.assertLessEqual(selected.validation_auc, 1.0)

        X_train_validation = pd.concat(
            [split.X_train, split.X_validation],
            ignore_index=True,
        )
        y_train_validation = np.concatenate(
            [split.y_train, split.y_validation]
        )
        calibrated_svm = calibrate_probability_model(
            create_model_pipeline("svm", random_state=13),
            "svm",
        )
        calibrated_svm.fit(X_train_validation, y_train_validation)
        probabilities = calibrated_svm.predict_proba(split.X_test)
        self.assertTrue(np.isfinite(probabilities).all())

    def test_fbeta_threshold_prioritizes_fake_recall(self) -> None:
        labels = np.asarray([0, 0, 0, 1, 1, 1])
        scores = np.asarray([0.1, 0.35, 0.45, 0.3, 0.55, 0.8])

        threshold = select_fbeta_threshold(labels, scores, beta=2)

        self.assertLess(threshold, 0.5)
        self.assertEqual(int(np.sum((scores >= threshold) & (labels == 1))), 3)

    def test_fbeta_threshold_rejects_invalid_scores(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite probabilities"):
            select_fbeta_threshold([0, 1], [0.2, float("nan")])

    def test_recall_threshold_meets_target_with_highest_cutoff(self) -> None:
        threshold = select_recall_threshold(
            labels=[0, 0, 1, 1],
            fake_scores=[0.1, 0.4, 0.3, 0.8],
            target_recall=1.0,
        )

        self.assertAlmostEqual(threshold, 0.3)

    def test_recall_threshold_rejects_invalid_target(self) -> None:
        with self.assertRaisesRegex(ValueError, "target_recall"):
            select_recall_threshold([0, 1], [0.1, 0.9], target_recall=0)


if __name__ == "__main__":
    unittest.main()
