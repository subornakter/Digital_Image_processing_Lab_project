# SignalSight experiment summary

Generated from the latest completed two-dataset run. Figures and source tables
are saved beside this report under `results/`.

## Held-out evaluation

| Dataset                    | Selected model      | Fake cutoff | Test images | Accuracy | Precision | Recall | F1    | ROC-AUC |
| -------------------------- | ------------------- | ----------- | ----------- | -------- | --------- | ------ | ----- | ------- |
| CIFAKE                     | svm                 | 26.3%       | 1500        | 91.5%    | 87.2%     | 97.2%  | 91.9% | 98.5%   |
| 140K High-Resolution Faces | logistic_regression | 18.9%       | 1500        | 77.7%    | 70.7%     | 94.8%  | 81.0% | 91.4%   |

## Feature-group ablation

| Dataset                    | Crop   | DIP group | Accuracy |
| -------------------------- | ------ | --------- | -------- |
| CIFAKE                     | 32 px  | fft       | 81.8%    |
| CIFAKE                     | 32 px  | noise     | 86.8%    |
| CIFAKE                     | 32 px  | wavelet   | 87.2%    |
| CIFAKE                     | 32 px  | texture   | 81.7%    |
| CIFAKE                     | 32 px  | edge      | 81.8%    |
| CIFAKE                     | 32 px  | color     | 81.3%    |
| CIFAKE                     | 32 px  | all       | 91.3%    |
| 140K High-Resolution Faces | 256 px | fft       | 63.3%    |
| 140K High-Resolution Faces | 256 px | noise     | 66.3%    |
| 140K High-Resolution Faces | 256 px | wavelet   | 68.5%    |
| 140K High-Resolution Faces | 256 px | texture   | 70.5%    |
| 140K High-Resolution Faces | 256 px | edge      | 62.9%    |
| 140K High-Resolution Faces | 256 px | color     | 68.1%    |
| 140K High-Resolution Faces | 256 px | all       | 76.4%    |

## Resolution study — 140K High-Resolution Faces

| Center crop | DIP group | Accuracy |
| ----------- | --------- | -------- |
| 32 px       | fft       | 63.0%    |
| 32 px       | noise     | 67.0%    |
| 32 px       | wavelet   | 68.7%    |
| 32 px       | texture   | 64.5%    |
| 32 px       | edge      | 64.8%    |
| 32 px       | color     | 62.3%    |
| 32 px       | all       | 69.3%    |
| 64 px       | fft       | 62.5%    |
| 64 px       | noise     | 66.5%    |
| 64 px       | wavelet   | 68.7%    |
| 64 px       | texture   | 65.5%    |
| 64 px       | edge      | 65.3%    |
| 64 px       | color     | 69.1%    |
| 64 px       | all       | 71.8%    |
| 128 px      | fft       | 62.4%    |
| 128 px      | noise     | 66.5%    |
| 128 px      | wavelet   | 66.7%    |
| 128 px      | texture   | 62.2%    |
| 128 px      | edge      | 64.9%    |
| 128 px      | color     | 66.9%    |
| 128 px      | all       | 71.5%    |
| 256 px      | fft       | 63.3%    |
| 256 px      | noise     | 66.3%    |
| 256 px      | wavelet   | 68.5%    |
| 256 px      | texture   | 70.5%    |
| 256 px      | edge      | 62.9%    |
| 256 px      | color     | 68.1%    |
| 256 px      | all       | 76.4%    |

## Cross-dataset transfer

| Train → test                        | In-domain accuracy | Transfer accuracy | Accuracy change |
| ----------------------------------- | ------------------ | ----------------- | --------------- |
| CIFAKE → 140K High-Resolution Faces | 91.3%              | 47.3%             | 44.0%           |
| 140K High-Resolution Faces → CIFAKE | 69.3%              | 50.2%             | 19.0%           |

## Interpretation

The fake cutoff for each selected model is optimized on validation data using
F2 (beta=2), prioritizing fake-image recall over precision. This can increase
the number of real images flagged as generated.

- **CIFAKE:** the strongest single-run feature group was **all** at 91.3% accuracy.
- **140K High-Resolution Faces:** the strongest single-run feature group was **all** at 76.4% accuracy.

Cross-dataset scores measure transfer between these specific sources; they should be read alongside the in-domain test scores.

## Figures

- [Feature-group ablation](ablation_comparison.png)
- [Resolution study](resolution_study.png)
- [Average spectra and radial power](spectral_analysis.png)
- [CIFAKE — confusion matrix](../cifake/confusion_matrix.png)
- [CIFAKE — ROC curve](../cifake/roc_curve.png)
- [CIFAKE — PCA and t-SNE](../cifake/feature_embedding.png)
- [140K High-Resolution Faces — confusion matrix](../highres_faces/confusion_matrix.png)
- [140K High-Resolution Faces — ROC curve](../highres_faces/roc_curve.png)
- [140K High-Resolution Faces — PCA and t-SNE](../highres_faces/feature_embedding.png)

## JPEG re-encoding comparison

See the [before/after preprocessing report](reencode_jpeg_comparison.md).
