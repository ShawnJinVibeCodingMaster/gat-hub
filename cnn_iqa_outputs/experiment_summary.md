# UWF Image Quality CNN Experiment

## Task

Binary image quality assessment for ultra-widefield fundus images. Label `1` is the positive class and means poor image quality; label `0` means good image quality.

## Data Split

- Train+validation:test split: 0.75:0.25
- Validation fraction inside train+validation: 0.20
- Train labels: {'0': 122, '1': 17}
- Validation labels: {'0': 31, '1': 4}
- Test labels: {'0': 52, '1': 7}

## Model And Training

- Model: 3-convolution CNN with group normalization, max pooling, adaptive average pooling, dropout, and a 2-class output layer.
- Image size: 224x224
- Maximum epochs: 35
- Batch size: 16
- Optimizer: AdamW, learning rate 0.0001, weight decay 0.0001
- LR scheduler: ReduceLROnPlateau on validation loss, factor 0.5, patience 3.
- Early stopping patience: 8, min delta 0.0001
- Best epoch / epochs run: 10 / 18
- Weighted sampler: False
- Class-weighted loss: True
- Threshold mode: val_youden; selected threshold = 0.613038
- Checkpoint selection: lowest validation loss.

## Final Metrics

| Split | ACC | AUC | Sensitivity/Recall | Specificity | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 0.7986 | 0.8525 | 0.4118 | 0.8525 | 104 | 18 | 10 | 7 |
| Validation | 0.8857 | 0.9194 | 1.0000 | 0.8710 | 27 | 4 | 0 | 4 |
| Test | 0.9153 | 0.9121 | 0.8571 | 0.9231 | 48 | 4 | 1 | 6 |

## Output Files

- `metrics.json`: machine-readable metrics and configuration.
- `predictions.csv`: test-set probabilities and predicted labels.
- `roc_curve.png`: ROC curve for the test set.
- `loss_curve.png`: train/validation loss by epoch.
- `best_model.pt`: model checkpoint with the lowest validation loss observed during training.

