# UWF Image Quality Feature-Engineering Experiment

## Feature Set

Handcrafted image-quality features were extracted from each UWF image: RGB/HSV/grayscale statistics, entropy, dark/bright pixel ratios, saturation ratios, channel ratios, Laplacian sharpness, Sobel gradient strength, edge density, center-vs-border statistics, and 4x4 block uniformity.

## Split

- Train labels: {'0': 122, '1': 17}
- Validation labels: {'0': 31, '1': 4}
- Test labels: {'0': 52, '1': 7}

## Model Selection

- Selected model: logistic_l2
- Candidate models: balanced logistic regression, balanced RBF-SVM, balanced random forest.
- Model and threshold were selected only on the validation set.
- Number of handcrafted features: 120

## Final Metrics

| Split | ACC | AUC | Sensitivity/Recall | Specificity | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 122 | 0 | 0 | 17 |
| Validation | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 31 | 0 | 0 | 4 |
| Test | 0.9322 | 0.9698 | 0.7143 | 0.9615 | 50 | 2 | 2 | 5 |

## Top Training Permutation Features

| Feature | Importance Mean | Importance Std |
| --- | ---: | ---: |
| gradient_skew | 0.00354 | 0.00236 |
| border_gray_max | 0.00145 | 0.00240 |
| saturation_std | 0.00124 | 0.00119 |
| gray_max | 0.00116 | 0.00200 |
| dark_ratio | 0.00113 | 0.00140 |
| center_gray_min | 0.00111 | 0.00092 |
| laplacian_var | 0.00106 | 0.00074 |
| laplacian_abs_mean | 0.00077 | 0.00076 |
| red_max | 0.00051 | 0.00039 |
| saturation_median | 0.00050 | 0.00058 |

## Output Files

- `features.csv`: extracted handcrafted feature table.
- `metrics.json`: machine-readable metrics and model-selection details.
- `predictions.csv`: test-set probabilities and predictions.
- `roc_curve.png`: test-set ROC curve.
- `feature_importance.csv`: training-set permutation importance.
- `feature_importance.png`: top handcrafted-feature importance chart.
- `confusion_matrix.png`: test-set confusion matrix.
- `metric_scores.png`: train/validation/test metric comparison.
