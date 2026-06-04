# UWF Image Quality Feature-Engineering Cross-Validation

## Protocol

- Outer folds: stratified 5-fold cross-validation.
- Inner validation fraction: 0.20.
- Each fold selects the classifier and threshold using only the inner validation set.
- Pooled metrics use one out-of-fold prediction for every image.

## Fold Metrics

| Fold | Model | ACC | AUC | Sensitivity/Recall | Specificity | TN | FP | FN | TP | Threshold |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | logistic_l2 | 0.9149 | 0.9959 | 0.3333 | 1.0000 | 41 | 0 | 4 | 2 | 0.972049 |
| 2 | logistic_l2 | 0.9149 | 0.9837 | 0.5000 | 0.9756 | 40 | 1 | 3 | 3 | 0.953409 |
| 3 | logistic_l2 | 0.9574 | 0.9959 | 0.6667 | 1.0000 | 41 | 0 | 2 | 4 | 0.949520 |
| 4 | svm_rbf | 0.8478 | 1.0000 | 1.0000 | 0.8293 | 34 | 7 | 0 | 5 | 0.034622 |
| 5 | logistic_l2 | 0.9348 | 0.9659 | 0.8000 | 0.9512 | 39 | 2 | 1 | 4 | 0.611716 |

## Aggregate Metrics

| Metric | Mean Across Folds | Std Across Folds | Pooled Out-of-Fold |
| --- | ---: | ---: | ---: |
| ACC | 0.9140 | 0.0409 | 0.9142 |
| AUC | 0.9883 | 0.0139 | 0.9756 |
| Sensitivity/Recall | 0.6600 | 0.2586 | 0.6429 |
| Specificity | 0.9512 | 0.0711 | 0.9512 |

- Pooled confusion matrix: TN=195, FP=10, FN=10, TP=18.

## Output Files

- `cv_roc_curve.png`: pooled out-of-fold ROC curve.
- `cv_confusion_matrix.png`: pooled out-of-fold confusion matrix.
- `cv_fold_metrics.png`: per-fold ACC/AUC/Sensitivity/Specificity chart.
- `fold_XX/roc_curve.png`: per-fold ROC curves.
- `fold_XX/confusion_matrix.png`: per-fold confusion matrices.
- `fold_XX/feature_importance.png`: per-fold training-feature importance charts.
