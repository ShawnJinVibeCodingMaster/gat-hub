# UWF Image Quality CNN Cross-Validation

## Protocol

- Outer folds: stratified 5-fold cross-validation.
- Inner validation fraction inside each outer training partition: 0.20.
- Checkpoint selection: lowest inner-validation loss.
- LR scheduler: ReduceLROnPlateau on validation loss; early stopping patience 8.
- Threshold mode: val_youden.
- Out-of-fold predictions are used for pooled ACC, AUC, Sensitivity/Recall, Specificity, and ROC.

## Fold Metrics

| Fold | ACC | AUC | Sensitivity/Recall | Specificity | TN | FP | FN | TP | Threshold |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9362 | 0.9675 | 1.0000 | 0.9268 | 38 | 3 | 0 | 6 | 0.602308 |
| 2 | 0.8298 | 0.7683 | 0.3333 | 0.9024 | 37 | 4 | 4 | 2 | 0.773052 |
| 3 | 0.8511 | 0.8862 | 0.8333 | 0.8537 | 35 | 6 | 1 | 5 | 0.410280 |
| 4 | 0.8261 | 0.9707 | 1.0000 | 0.8049 | 33 | 8 | 0 | 5 | 0.378550 |
| 5 | 0.8261 | 0.8976 | 0.6000 | 0.8537 | 35 | 6 | 2 | 3 | 0.601560 |

## Aggregate Metrics

| Metric | Mean Across Folds | Std Across Folds | Pooled Out-of-Fold |
| --- | ---: | ---: | ---: |
| ACC | 0.8538 | 0.0472 | 0.8541 |
| AUC | 0.8980 | 0.0823 | 0.8826 |
| Sensitivity/Recall | 0.7533 | 0.2864 | 0.7500 |
| Specificity | 0.8683 | 0.0475 | 0.8683 |

- Pooled confusion matrix: TN=178, FP=27, FN=7, TP=21.

## Output Files

- `cv_metrics.json`: fold metrics, aggregate metrics, and configuration.
- `cv_predictions.csv`: one out-of-fold prediction for every labelled image.
- `cv_roc_curve.png`: ROC curve from pooled out-of-fold probabilities.
- `fold_XX/`: per-fold splits, checkpoint, metrics, predictions, ROC, and loss curve.
