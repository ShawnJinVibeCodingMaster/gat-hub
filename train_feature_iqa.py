import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.stats import skew
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


LABEL_COL = "image quality level"
IMAGE_COL = "image"


@dataclass
class FeatureExperimentConfig:
    data_dir: str
    label_csv: str
    output_dir: str
    feature_size: int
    test_size: float
    val_size: float
    seed: int
    cv_folds: int
    threshold_mode: str


def parse_args():
    parser = argparse.ArgumentParser(
        description="Handcrafted feature-engineering baseline for UWF image quality assessment."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("Task 1 Image Quality Assessment")
        / "Task 1 Image Quality Assessment"
        / "1. Images"
        / "1. Training",
    )
    parser.add_argument("--label-csv", type=Path, default=Path("label.csv"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("feature_iqa_outputs"),
        help="Directory for metrics, predictions, plots, and extracted features.",
    )
    parser.add_argument(
        "--feature-size",
        type=int,
        default=256,
        help="Images are resized to this square size before feature extraction.",
    )
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--val-size", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        help="Run stratified k-fold cross-validation when greater than 1.",
    )
    parser.add_argument(
        "--threshold-mode",
        choices=["val_youden", "fixed_0_5"],
        default="val_youden",
    )
    return parser.parse_args()


def read_labels(label_csv: Path, image_dir: Path) -> pd.DataFrame:
    frame = pd.read_csv(label_csv)
    required = {IMAGE_COL, LABEL_COL}
    missing_cols = required - set(frame.columns)
    if missing_cols:
        raise ValueError(f"Missing required CSV columns: {sorted(missing_cols)}")
    frame = frame[[IMAGE_COL, LABEL_COL]].copy()
    frame[LABEL_COL] = frame[LABEL_COL].astype(int)
    if not set(frame[LABEL_COL].unique()).issubset({0, 1}):
        raise ValueError("Labels must be binary: 0=quality good, 1=quality bad.")
    if frame[IMAGE_COL].duplicated().any():
        duplicates = frame.loc[frame[IMAGE_COL].duplicated(), IMAGE_COL].tolist()
        raise ValueError(f"Duplicate image names in labels: {duplicates[:10]}")

    exists = frame[IMAGE_COL].map(lambda name: (image_dir / name).exists())
    missing = frame.loc[~exists, IMAGE_COL].tolist()
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} labelled images are missing under {image_dir}: {missing[:10]}"
        )
    available = {path.name for path in image_dir.glob("*.jpg")}
    unlabelled = sorted(available - set(frame[IMAGE_COL]))
    if unlabelled:
        raise ValueError(f"{len(unlabelled)} jpg images have no labels: {unlabelled[:10]}")
    return frame


def safe_stats(values: np.ndarray, prefix: str):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        values = np.asarray([0.0], dtype=np.float64)
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_p05": float(np.percentile(values, 5)),
        f"{prefix}_p25": float(np.percentile(values, 25)),
        f"{prefix}_median": float(np.percentile(values, 50)),
        f"{prefix}_p75": float(np.percentile(values, 75)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_skew": float(skew(values, bias=False)) if values.size > 2 else 0.0,
    }


def gray_entropy(gray_values: np.ndarray):
    hist, _ = np.histogram(gray_values, bins=32, range=(0.0, 1.0), density=False)
    prob = hist.astype(np.float64)
    total = prob.sum()
    if total <= 0:
        return 0.0
    prob = prob[prob > 0] / total
    return float(-(prob * np.log2(prob)).sum())


def masked_values(array: np.ndarray, mask: np.ndarray):
    values = array[mask]
    if values.size == 0:
        return array.reshape(-1)
    return values


def extract_image_features(image_path: Path, feature_size: int):
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize((feature_size, feature_size), Image.BILINEAR)
        rgb = np.asarray(image, dtype=np.float32) / 255.0
        hsv = np.asarray(image.convert("HSV"), dtype=np.float32) / 255.0

    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    gray = 0.299 * red + 0.587 * green + 0.114 * blue

    mask = gray > 0.035
    mask_ratio = float(mask.mean())
    gray_m = masked_values(gray, mask)
    red_m = masked_values(red, mask)
    green_m = masked_values(green, mask)
    blue_m = masked_values(blue, mask)
    sat_m = masked_values(saturation, mask)
    val_m = masked_values(value, mask)

    laplacian = ndimage.laplace(gray)
    sobel_x = ndimage.sobel(gray, axis=1)
    sobel_y = ndimage.sobel(gray, axis=0)
    grad_mag = np.hypot(sobel_x, sobel_y)
    lap_m = masked_values(laplacian, mask)
    grad_m = masked_values(grad_mag, mask)

    features = {
        "foreground_ratio": mask_ratio,
        "gray_entropy": gray_entropy(gray_m),
        "dark_ratio": float(np.mean(gray_m < 0.12)),
        "very_dark_ratio": float(np.mean(gray_m < 0.05)),
        "bright_ratio": float(np.mean(gray_m > 0.85)),
        "very_bright_ratio": float(np.mean(gray_m > 0.95)),
        "low_saturation_ratio": float(np.mean(sat_m < 0.15)),
        "high_saturation_ratio": float(np.mean(sat_m > 0.75)),
        "red_green_ratio": float((red_m.mean() + 1e-6) / (green_m.mean() + 1e-6)),
        "blue_green_ratio": float((blue_m.mean() + 1e-6) / (green_m.mean() + 1e-6)),
        "red_blue_ratio": float((red_m.mean() + 1e-6) / (blue_m.mean() + 1e-6)),
        "laplacian_var": float(np.var(lap_m)),
        "laplacian_abs_mean": float(np.mean(np.abs(lap_m))),
        "gradient_mean": float(np.mean(grad_m)),
        "gradient_std": float(np.std(grad_m)),
        "edge_density": float(np.mean(grad_m > 0.16)),
        "strong_edge_density": float(np.mean(grad_m > 0.28)),
    }

    for name, values in [
        ("gray", gray_m),
        ("red", red_m),
        ("green", green_m),
        ("blue", blue_m),
        ("hue", masked_values(hue, mask)),
        ("saturation", sat_m),
        ("value", val_m),
        ("gradient", grad_m),
    ]:
        features.update(safe_stats(values, name))

    h, w = gray.shape
    center = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    center_mask = mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    border_mask = mask.copy()
    border_mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = False
    center_gray = masked_values(center, center_mask)
    border_gray = masked_values(gray, border_mask)
    features.update(safe_stats(center_gray, "center_gray"))
    features.update(safe_stats(border_gray, "border_gray"))
    features["center_border_mean_diff"] = float(np.mean(center_gray) - np.mean(border_gray))
    features["center_border_std_diff"] = float(np.std(center_gray) - np.std(border_gray))

    block_means = []
    block_stds = []
    for row in range(4):
        for col in range(4):
            y0, y1 = row * h // 4, (row + 1) * h // 4
            x0, x1 = col * w // 4, (col + 1) * w // 4
            block = gray[y0:y1, x0:x1]
            block_mask = mask[y0:y1, x0:x1]
            vals = masked_values(block, block_mask)
            block_means.append(float(np.mean(vals)))
            block_stds.append(float(np.std(vals)))
    features["block_mean_std"] = float(np.std(block_means))
    features["block_std_mean"] = float(np.mean(block_stds))
    features["block_std_std"] = float(np.std(block_stds))

    return features


def build_feature_frame(labels: pd.DataFrame, image_dir: Path, feature_size: int):
    rows = []
    for index, row in labels.iterrows():
        image_name = row[IMAGE_COL]
        features = extract_image_features(image_dir / image_name, feature_size)
        features[IMAGE_COL] = image_name
        features[LABEL_COL] = int(row[LABEL_COL])
        rows.append(features)
        if (index + 1) % 25 == 0 or index + 1 == len(labels):
            print(f"Extracted features for {index + 1}/{len(labels)} images")
    frame = pd.DataFrame(rows)
    leading = [IMAGE_COL, LABEL_COL]
    return frame[leading + [col for col in frame.columns if col not in leading]]


def label_counts(frame: pd.DataFrame):
    return {
        str(k): int(v) for k, v in frame[LABEL_COL].value_counts().sort_index().items()
    }


def split_train_validation(frame: pd.DataFrame, val_size: float, seed: int):
    train_frame, val_frame = train_test_split(
        frame,
        test_size=val_size,
        stratify=frame[LABEL_COL],
        random_state=seed,
    )
    return train_frame.reset_index(drop=True), val_frame.reset_index(drop=True)


def feature_columns(frame: pd.DataFrame):
    return [col for col in frame.columns if col not in {IMAGE_COL, LABEL_COL}]


def candidate_models(seed: int):
    return {
        "logistic_l2": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        C=0.5,
                        solver="liblinear",
                        max_iter=3000,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "svm_rbf": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=5,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
    }


def get_scores(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    if hasattr(model, "decision_function"):
        decision = model.decision_function(x)
        return 1.0 / (1.0 + np.exp(-decision))
    return model.predict(x).astype(float)


def choose_threshold(y_true, y_score, mode: str):
    if mode == "fixed_0_5" or len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    scores = tpr[finite] - fpr[finite]
    return float(thresholds[finite][int(np.argmax(scores))])


def metric_dict_from_predictions(y_true, y_score, y_pred, threshold):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError:
        auc = math.nan
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": float(auc),
        "sensitivity_recall": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "threshold": None if threshold is None else float(threshold),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def metric_dict(y_true, y_score, threshold):
    y_pred = (y_score >= threshold).astype(int)
    return metric_dict_from_predictions(y_true, y_score, y_pred, threshold)


def save_roc_curve(y_true, y_score, output_path: Path, title: str):
    plt.figure(figsize=(6.4, 4.8))
    if len(np.unique(y_true)) < 2:
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
        label = "ROC AUC undefined"
    else:
        fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
        auc = roc_auc_score(y_true, y_score)
        plt.plot(fpr, tpr, linewidth=2, label=f"ROC AUC = {auc:.3f}")
        label = "Random"
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label=label)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate / Sensitivity")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_confusion_matrix_plot(metrics: dict, output_path: Path, title: str):
    cm = metrics["confusion_matrix"]
    matrix = np.asarray([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=int)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1], labels=["Pred 0\nGood", "Pred 1\nBad"])
    ax.set_yticks([0, 1], labels=["True 0\nGood", "True 1\nBad"])
    ax.set_title(title)
    for row in range(2):
        for col in range(2):
            color = "white" if matrix[row, col] > matrix.max() * 0.55 else "black"
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color=color, fontsize=14)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_metric_bar_plot(metric_rows, output_path: Path, title: str):
    labels = [row["label"] for row in metric_rows]
    metrics = ["accuracy", "auc", "sensitivity_recall", "specificity"]
    display = ["ACC", "AUC", "Sensitivity", "Specificity"]
    values = np.asarray([[row[key] for key in metrics] for row in metric_rows], dtype=float)
    x = np.arange(len(display))
    width = min(0.8 / max(len(labels), 1), 0.26)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for index, label in enumerate(labels):
        offset = (index - (len(labels) - 1) / 2) * width
        bars = ax.bar(x + offset, values[index], width=width, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(x, display)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_feature_importance_plot(importance: pd.DataFrame, output_path: Path, top_n: int = 15):
    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#2ca02c", alpha=0.85)
    ax.set_xlabel("Permutation importance")
    ax.set_title(f"Top {len(top)} Handcrafted Image Features")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_cv_fold_metric_plot(fold_metrics, output_path: Path):
    metrics = ["accuracy", "auc", "sensitivity_recall", "specificity"]
    display = ["ACC", "AUC", "Sensitivity", "Specificity"]
    folds = [f"Fold {row['fold']}" for row in fold_metrics]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(folds))
    for key, label in zip(metrics, display):
        values = [row["metrics"][key] for row in fold_metrics]
        ax.plot(x, values, marker="o", linewidth=2, label=label)
    ax.set_xticks(x, folds, rotation=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Feature Engineering Metrics Across CV Folds")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def write_predictions(names, y_true, y_score, threshold, output_path: Path):
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "true_label", "prob_quality_bad", "pred_label"])
        for name, label, score in zip(names, y_true.tolist(), y_score.tolist()):
            writer.writerow([name, int(label), float(score), int(score >= threshold)])


def select_model(train_frame, val_frame, features, seed: int, threshold_mode: str):
    x_train = train_frame[features].to_numpy(dtype=np.float64)
    y_train = train_frame[LABEL_COL].to_numpy(dtype=np.int64)
    x_val = val_frame[features].to_numpy(dtype=np.float64)
    y_val = val_frame[LABEL_COL].to_numpy(dtype=np.int64)

    candidates = candidate_models(seed)
    rows = []
    best_name = None
    best_model = None
    best_auc = -math.inf
    for name, estimator in candidates.items():
        model = clone(estimator)
        model.fit(x_train, y_train)
        val_score = get_scores(model, x_val)
        try:
            auc = float(roc_auc_score(y_val, val_score))
        except ValueError:
            auc = math.nan
        threshold = choose_threshold(y_val, val_score, threshold_mode)
        val_metrics = metric_dict(y_val, val_score, threshold)
        rows.append({"model": name, "val_auc": auc, "val_metrics": val_metrics})
        comparable_auc = -math.inf if math.isnan(auc) else auc
        if comparable_auc > best_auc:
            best_auc = comparable_auc
            best_name = name
            best_model = model
    return best_name, best_model, rows


def evaluate_split(train_frame, val_frame, eval_frame, config, output_dir, seed, eval_name):
    output_dir.mkdir(parents=True, exist_ok=True)
    features = feature_columns(train_frame)
    selected_name, model, model_selection = select_model(
        train_frame, val_frame, features, seed, config.threshold_mode
    )

    x_train = train_frame[features].to_numpy(dtype=np.float64)
    y_train = train_frame[LABEL_COL].to_numpy(dtype=np.int64)
    x_val = val_frame[features].to_numpy(dtype=np.float64)
    y_val = val_frame[LABEL_COL].to_numpy(dtype=np.int64)
    x_eval = eval_frame[features].to_numpy(dtype=np.float64)
    y_eval = eval_frame[LABEL_COL].to_numpy(dtype=np.int64)

    train_score = get_scores(model, x_train)
    val_score = get_scores(model, x_val)
    eval_score = get_scores(model, x_eval)
    threshold = choose_threshold(y_val, val_score, config.threshold_mode)
    train_metrics = metric_dict(y_train, train_score, threshold)
    val_metrics = metric_dict(y_val, val_score, threshold)
    eval_metrics = metric_dict(y_eval, eval_score, threshold)

    write_predictions(
        eval_frame[IMAGE_COL],
        y_eval,
        eval_score,
        threshold,
        output_dir / "predictions.csv",
    )
    save_roc_curve(
        y_eval,
        eval_score,
        output_dir / "roc_curve.png",
        f"Feature Engineering {eval_name.title()} ROC",
    )

    importance = compute_feature_importance(model, x_train, y_train, features, seed)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    save_feature_importance_plot(importance, output_dir / "feature_importance.png")

    metrics = {
        "config": asdict(config),
        "label_meaning": {"0": "quality good", "1": "quality bad"},
        "selected_model": selected_name,
        "model_selection": model_selection,
        "threshold_source": "validation",
        "train_counts": label_counts(train_frame),
        "val_counts": label_counts(val_frame),
        f"{eval_name.lower()}_counts": label_counts(eval_frame),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        f"{eval_name.lower()}_metrics": eval_metrics,
        "num_features": len(features),
        "feature_importance_source": "training",
        "top_features": importance.head(15).to_dict(orient="records"),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_confusion_matrix_plot(
        eval_metrics,
        output_dir / "confusion_matrix.png",
        f"Feature Engineering {eval_name.title()} Confusion Matrix",
    )
    return {
        "metrics": metrics,
        "model": model,
        "selected_model": selected_name,
        "threshold": threshold,
        "eval_score": eval_score,
        "eval_pred": (eval_score >= threshold).astype(int),
        "eval_true": y_eval,
        "eval_names": eval_frame[IMAGE_COL].tolist(),
    }


def compute_feature_importance(model, x_val, y_val, features, seed):
    if len(np.unique(y_val)) < 2:
        return pd.DataFrame({"feature": features, "importance_mean": 0.0, "importance_std": 0.0})
    try:
        result = permutation_importance(
            model,
            x_val,
            y_val,
            scoring="roc_auc",
            n_repeats=30,
            random_state=seed,
            n_jobs=-1,
        )
        frame = pd.DataFrame(
            {
                "feature": features,
                "importance_mean": result.importances_mean,
                "importance_std": result.importances_std,
            }
        )
        return frame.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    except Exception:
        return pd.DataFrame({"feature": features, "importance_mean": 0.0, "importance_std": 0.0})


def metric_table_row(split: str, metrics: dict):
    cm = metrics["confusion_matrix"]
    return (
        f"| {split} | {metrics['accuracy']:.4f} | {metrics['auc']:.4f} | "
        f"{metrics['sensitivity_recall']:.4f} | {metrics['specificity']:.4f} | "
        f"{cm['tn']} | {cm['fp']} | {cm['fn']} | {cm['tp']} |"
    )


def write_holdout_summary(metrics, output_path: Path):
    lines = [
        "# UWF Image Quality Feature-Engineering Experiment",
        "",
        "## Feature Set",
        "",
        "Handcrafted image-quality features were extracted from each UWF image: RGB/HSV/grayscale statistics, entropy, dark/bright pixel ratios, saturation ratios, channel ratios, Laplacian sharpness, Sobel gradient strength, edge density, center-vs-border statistics, and 4x4 block uniformity.",
        "",
        "## Split",
        "",
        f"- Train labels: {metrics['train_counts']}",
        f"- Validation labels: {metrics['val_counts']}",
        f"- Test labels: {metrics['test_counts']}",
        "",
        "## Model Selection",
        "",
        f"- Selected model: {metrics['selected_model']}",
        "- Candidate models: balanced logistic regression, balanced RBF-SVM, balanced random forest.",
        "- Model and threshold were selected only on the validation set.",
        f"- Number of handcrafted features: {metrics['num_features']}",
        "",
        "## Final Metrics",
        "",
        "| Split | ACC | AUC | Sensitivity/Recall | Specificity | TN | FP | FN | TP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        metric_table_row("Train", metrics["train_metrics"]),
        metric_table_row("Validation", metrics["val_metrics"]),
        metric_table_row("Test", metrics["test_metrics"]),
        "",
        "## Top Training Permutation Features",
        "",
        "| Feature | Importance Mean | Importance Std |",
        "| --- | ---: | ---: |",
    ]
    for row in metrics["top_features"][:10]:
        lines.append(
            f"| {row['feature']} | {row['importance_mean']:.5f} | {row['importance_std']:.5f} |"
        )
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            "- `features.csv`: extracted handcrafted feature table.",
            "- `metrics.json`: machine-readable metrics and model-selection details.",
            "- `predictions.csv`: test-set probabilities and predictions.",
            "- `roc_curve.png`: test-set ROC curve.",
            "- `feature_importance.csv`: training-set permutation importance.",
            "- `feature_importance.png`: top handcrafted-feature importance chart.",
            "- `confusion_matrix.png`: test-set confusion matrix.",
            "- `metric_scores.png`: train/validation/test metric comparison.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_holdout(feature_frame, config, output_dir):
    train_val_frame, test_frame = train_test_split(
        feature_frame,
        test_size=config.test_size,
        stratify=feature_frame[LABEL_COL],
        random_state=config.seed,
    )
    train_frame, val_frame = split_train_validation(
        train_val_frame, config.val_size, config.seed + 17
    )
    test_frame = test_frame.reset_index(drop=True)
    train_frame.to_csv(output_dir / "train_split.csv", index=False)
    val_frame.to_csv(output_dir / "val_split.csv", index=False)
    test_frame.to_csv(output_dir / "test_split.csv", index=False)

    result = evaluate_split(
        train_frame, val_frame, test_frame, config, output_dir, config.seed, "test"
    )
    metrics = result["metrics"]
    save_metric_bar_plot(
        [
            {"label": "Train", **metrics["train_metrics"]},
            {"label": "Validation", **metrics["val_metrics"]},
            {"label": "Test", **metrics["test_metrics"]},
        ],
        output_dir / "metric_scores.png",
        "Feature Engineering Holdout Metrics",
    )
    write_holdout_summary(result["metrics"], output_dir / "experiment_summary.md")
    print("\nFeature-engineering holdout test metrics")
    print(json.dumps(result["metrics"]["test_metrics"], ensure_ascii=False, indent=2))
    print(f"\nOutputs saved to: {output_dir}")


def write_cv_predictions(rows: list[dict], output_path: Path):
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "fold",
                "image",
                "true_label",
                "prob_quality_bad",
                "pred_label",
                "fold_threshold",
                "selected_model",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_cv_summary(cv_metrics, output_path: Path):
    lines = [
        "# UWF Image Quality Feature-Engineering Cross-Validation",
        "",
        "## Protocol",
        "",
        f"- Outer folds: stratified {cv_metrics['config']['cv_folds']}-fold cross-validation.",
        f"- Inner validation fraction: {cv_metrics['config']['val_size']:.2f}.",
        "- Each fold selects the classifier and threshold using only the inner validation set.",
        "- Pooled metrics use one out-of-fold prediction for every image.",
        "",
        "## Fold Metrics",
        "",
        "| Fold | Model | ACC | AUC | Sensitivity/Recall | Specificity | TN | FP | FN | TP | Threshold |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in cv_metrics["fold_metrics"]:
        metrics = row["metrics"]
        cm = metrics["confusion_matrix"]
        lines.append(
            f"| {row['fold']} | {row['selected_model']} | {metrics['accuracy']:.4f} | "
            f"{metrics['auc']:.4f} | {metrics['sensitivity_recall']:.4f} | "
            f"{metrics['specificity']:.4f} | {cm['tn']} | {cm['fp']} | {cm['fn']} | {cm['tp']} | "
            f"{metrics['threshold']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Aggregate Metrics",
            "",
            "| Metric | Mean Across Folds | Std Across Folds | Pooled Out-of-Fold |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for key, label in [
        ("accuracy", "ACC"),
        ("auc", "AUC"),
        ("sensitivity_recall", "Sensitivity/Recall"),
        ("specificity", "Specificity"),
    ]:
        lines.append(
            f"| {label} | {cv_metrics['cv_mean'][key]:.4f} | "
            f"{cv_metrics['cv_std'][key]:.4f} | "
            f"{cv_metrics['pooled_out_of_fold_metrics'][key]:.4f} |"
        )
    cm = cv_metrics["pooled_out_of_fold_metrics"]["confusion_matrix"]
    lines.append("")
    lines.append(f"- Pooled confusion matrix: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}.")
    lines.extend(
        [
            "",
            "## Output Files",
            "",
            "- `cv_roc_curve.png`: pooled out-of-fold ROC curve.",
            "- `cv_confusion_matrix.png`: pooled out-of-fold confusion matrix.",
            "- `cv_fold_metrics.png`: per-fold ACC/AUC/Sensitivity/Specificity chart.",
            "- `fold_XX/roc_curve.png`: per-fold ROC curves.",
            "- `fold_XX/confusion_matrix.png`: per-fold confusion matrices.",
            "- `fold_XX/feature_importance.png`: per-fold training-feature importance charts.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_cross_validation(feature_frame, config, output_dir):
    min_class_count = int(feature_frame[LABEL_COL].value_counts().min())
    if config.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2 for cross-validation.")
    if config.cv_folds > min_class_count:
        raise ValueError(
            f"--cv-folds={config.cv_folds} exceeds minority class count {min_class_count}."
        )

    splitter = StratifiedKFold(
        n_splits=config.cv_folds, shuffle=True, random_state=config.seed
    )
    fold_metrics = []
    cv_rows = []
    all_true = []
    all_score = []
    all_pred = []

    for fold, (train_val_idx, eval_idx) in enumerate(
        splitter.split(feature_frame[IMAGE_COL], feature_frame[LABEL_COL]), start=1
    ):
        fold_dir = output_dir / f"fold_{fold:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fold_train_val = feature_frame.iloc[train_val_idx].reset_index(drop=True)
        fold_eval = feature_frame.iloc[eval_idx].reset_index(drop=True)
        fold_train, fold_val = split_train_validation(
            fold_train_val, config.val_size, config.seed + 1000 + fold
        )
        fold_train.to_csv(fold_dir / "train_split.csv", index=False)
        fold_val.to_csv(fold_dir / "val_split.csv", index=False)
        fold_eval.to_csv(fold_dir / "eval_split.csv", index=False)

        print(f"\n===== Feature CV fold {fold}/{config.cv_folds} =====")
        result = evaluate_split(
            fold_train,
            fold_val,
            fold_eval,
            config,
            fold_dir,
            config.seed + 100 * fold,
            "eval",
        )
        metrics = result["metrics"]["eval_metrics"]
        fold_metrics.append(
            {
                "fold": fold,
                "selected_model": result["selected_model"],
                "train_counts": label_counts(fold_train),
                "val_counts": label_counts(fold_val),
                "eval_counts": label_counts(fold_eval),
                "metrics": metrics,
            }
        )
        for name, true_label, score, pred_label in zip(
            result["eval_names"],
            result["eval_true"].tolist(),
            result["eval_score"].tolist(),
            result["eval_pred"].tolist(),
        ):
            cv_rows.append(
                {
                    "fold": fold,
                    "image": name,
                    "true_label": int(true_label),
                    "prob_quality_bad": float(score),
                    "pred_label": int(pred_label),
                    "fold_threshold": float(result["threshold"]),
                    "selected_model": result["selected_model"],
                }
            )
        all_true.extend(result["eval_true"].tolist())
        all_score.extend(result["eval_score"].tolist())
        all_pred.extend(result["eval_pred"].tolist())

    all_true = np.asarray(all_true, dtype=np.int64)
    all_score = np.asarray(all_score, dtype=np.float64)
    all_pred = np.asarray(all_pred, dtype=np.int64)
    pooled_metrics = metric_dict_from_predictions(all_true, all_score, all_pred, None)
    metric_keys = ["accuracy", "auc", "sensitivity_recall", "specificity"]
    cv_mean = {
        key: float(np.nanmean([row["metrics"][key] for row in fold_metrics]))
        for key in metric_keys
    }
    cv_std = {
        key: float(np.nanstd([row["metrics"][key] for row in fold_metrics], ddof=1))
        for key in metric_keys
    }
    cv_metrics = {
        "config": asdict(config),
        "label_meaning": {"0": "quality good", "1": "quality bad"},
        "fold_metrics": fold_metrics,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "pooled_out_of_fold_metrics": pooled_metrics,
    }
    write_cv_predictions(cv_rows, output_dir / "cv_predictions.csv")
    save_roc_curve(
        all_true,
        all_score,
        output_dir / "cv_roc_curve.png",
        "Feature Engineering Cross-Validation ROC",
    )
    save_confusion_matrix_plot(
        pooled_metrics,
        output_dir / "cv_confusion_matrix.png",
        "Feature Engineering Pooled CV Confusion Matrix",
    )
    save_cv_fold_metric_plot(fold_metrics, output_dir / "cv_fold_metrics.png")
    (output_dir / "cv_metrics.json").write_text(
        json.dumps(cv_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_cv_summary(cv_metrics, output_dir / "cv_summary.md")
    print("\nFeature-engineering CV pooled out-of-fold metrics")
    print(json.dumps(pooled_metrics, ensure_ascii=False, indent=2))
    print(f"\nCV outputs saved to: {output_dir}")


def main():
    args = parse_args()
    image_dir = args.data_dir.resolve()
    label_csv = args.label_csv.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = FeatureExperimentConfig(
        data_dir=str(image_dir),
        label_csv=str(label_csv),
        output_dir=str(output_dir),
        feature_size=args.feature_size,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
        cv_folds=args.cv_folds,
        threshold_mode=args.threshold_mode,
    )

    labels = read_labels(label_csv, image_dir)
    features = build_feature_frame(labels, image_dir, args.feature_size)
    features.to_csv(output_dir / "features.csv", index=False)

    if args.cv_folds > 1:
        run_cross_validation(features, config, output_dir)
    else:
        run_holdout(features, config, output_dir)


if __name__ == "__main__":
    main()
