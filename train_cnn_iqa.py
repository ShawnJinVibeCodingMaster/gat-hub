import argparse
import copy
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms


LABEL_COL = "image quality level"
IMAGE_COL = "image"


@dataclass
class ExperimentConfig:
    data_dir: str
    label_csv: str
    output_dir: str
    image_size: int
    test_size: float
    val_size: float
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    seed: int
    early_stop_patience: int
    min_delta: float
    use_weighted_sampler: bool
    use_class_weights: bool
    num_workers: int
    threshold_mode: str
    cv_folds: int


class UwfImageQualityDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, image_dir: Path, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image_path = self.image_dir / row[IMAGE_COL]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = int(row[LABEL_COL])
        return image, torch.tensor(label, dtype=torch.long), row[IMAGE_COL]


class SmallIqaCNN(nn.Module):
    """Three-convolution CNN for binary UWF image quality classification."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, padding=2),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def seed_worker(worker_id, base_seed: int):
    worker_seed = (base_seed + worker_id) % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a 2-3 layer CNN for UWF image quality assessment."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("Task 1 Image Quality Assessment")
        / "Task 1 Image Quality Assessment"
        / "1. Images"
        / "1. Training",
        help="Directory containing the 233 IQA jpg images.",
    )
    parser.add_argument(
        "--label-csv",
        type=Path,
        default=Path("label.csv"),
        help="CSV with columns image and image quality level.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("cnn_iqa_outputs"),
        help="Directory for metrics, figures, predictions, and model weights.",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.20,
        help="Validation fraction taken from the non-test portion, or from each CV training portion.",
    )
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=8,
        help="Stop training when validation loss does not improve for this many epochs. Use 0 to disable.",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
        help="Minimum validation-loss improvement required to reset early stopping.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=0,
        help="Run stratified k-fold cross-validation when greater than 1. Use 5 for the requested CV experiment.",
    )
    parser.add_argument(
        "--weighted-sampler",
        action="store_true",
        help="Oversample the minority quality-bad class in training. Disabled by default because class-weighted loss is already enabled.",
    )
    parser.add_argument(
        "--no-class-weights",
        action="store_true",
        help="Disable class weights in CrossEntropyLoss.",
    )
    parser.add_argument(
        "--threshold-mode",
        choices=["val_youden", "train_youden", "fixed_0_5"],
        default="val_youden",
        help="How to convert quality-bad probabilities into binary predictions.",
    )
    return parser.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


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

    exists = frame[IMAGE_COL].map(lambda name: (image_dir / name).exists())
    missing = frame.loc[~exists, IMAGE_COL].tolist()
    if missing:
        preview = ", ".join(missing[:10])
        raise FileNotFoundError(
            f"{len(missing)} images from labels are missing under {image_dir}: {preview}"
        )

    available = {path.name for path in image_dir.glob("*.jpg")}
    labelled = set(frame[IMAGE_COL])
    unlabelled = sorted(available - labelled)
    if unlabelled:
        preview = ", ".join(unlabelled[:10])
        raise ValueError(
            f"{len(unlabelled)} jpg images do not have labels in {label_csv}: {preview}"
        )
    return frame


def build_transforms(image_size: int):
    train_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(image_size, scale=(0.92, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=8),
            transforms.ColorJitter(
                brightness=0.08, contrast=0.08, saturation=0.06, hue=0.01
            ),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return train_transform, eval_transform


def make_loader(
    frame: pd.DataFrame,
    image_dir: Path,
    transform,
    batch_size: int,
    shuffle: bool,
    weighted_sampler: bool,
    num_workers: int,
    seed: int,
):
    dataset = UwfImageQualityDataset(frame, image_dir, transform)
    sampler = None
    generator = torch.Generator()
    generator.manual_seed(seed)
    if weighted_sampler:
        counts = frame[LABEL_COL].value_counts().sort_index().to_dict()
        weights = [1.0 / counts[int(label)] for label in frame[LABEL_COL].tolist()]
        sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(weights),
            num_samples=len(weights),
            replacement=True,
            generator=generator,
        )
        shuffle = False

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=partial(seed_worker, base_seed=seed) if num_workers > 0 else None,
        generator=generator,
    )


def class_weight_tensor(frame: pd.DataFrame, device: torch.device):
    counts = frame[LABEL_COL].value_counts().sort_index()
    total = counts.sum()
    weights = [total / (len(counts) * counts[label]) for label in [0, 1]]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_count = 0
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_count += batch_size
    return total_loss / max(total_count, 1)


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    names = []
    y_true = []
    y_score = []
    total_loss = 0.0
    total_count = 0
    criterion = nn.CrossEntropyLoss()
    for images, labels, batch_names in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        probabilities = torch.softmax(logits, dim=1)[:, 1]

        names.extend(batch_names)
        y_true.extend(labels.cpu().numpy().tolist())
        y_score.extend(probabilities.cpu().numpy().tolist())
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_count += batch_size
    return {
        "names": names,
        "y_true": np.asarray(y_true, dtype=np.int64),
        "y_score": np.asarray(y_score, dtype=np.float64),
        "loss": total_loss / max(total_count, 1),
    }


def choose_threshold(y_true: np.ndarray, y_score: np.ndarray, mode: str) -> float:
    if mode == "fixed_0_5":
        return 0.5
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    scores = tpr[finite] - fpr[finite]
    return float(thresholds[finite][int(np.argmax(scores))])


def metric_dict_from_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred: np.ndarray,
    threshold: float | None,
):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError:
        auc = math.nan
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": float(auc),
        "sensitivity_recall": float(sensitivity),
        "specificity": float(specificity),
        "threshold": None if threshold is None else float(threshold),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def metric_dict(y_true: np.ndarray, y_score: np.ndarray, threshold: float):
    y_pred = (y_score >= threshold).astype(int)
    return metric_dict_from_predictions(y_true, y_score, y_pred, threshold)


def save_roc_curve(y_true: np.ndarray, y_score: np.ndarray, output_path: Path):
    plt.figure(figsize=(6.4, 4.8))
    if len(np.unique(y_true)) < 2:
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
        plt.text(
            0.5,
            0.5,
            "ROC AUC undefined\nsingle-class y_true",
            ha="center",
            va="center",
        )
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate / Sensitivity")
        plt.title("UWF Image Quality CNN ROC Curve")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(output_path, dpi=160)
        plt.close()
        return

    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
    auc = roc_auc_score(y_true, y_score)
    plt.plot(fpr, tpr, label=f"ROC AUC = {auc:.3f}", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate / Sensitivity")
    plt.title("UWF Image Quality CNN ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_loss_curve(history, output_path: Path):
    plt.figure(figsize=(7.2, 4.8))
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_smooth = ema_smooth(train_loss)
    val_smooth = ema_smooth(val_loss)
    best_row = min(history, key=lambda row: row["val_loss"])
    stop_epoch = epochs[-1]

    plt.plot(
        epochs,
        train_loss,
        color="#1f77b4",
        alpha=0.20,
        linewidth=1.2,
        label="Train loss (raw)",
    )
    plt.plot(
        epochs,
        val_loss,
        color="#ff7f0e",
        alpha=0.22,
        linewidth=1.2,
        label="Validation loss (raw)",
    )
    plt.plot(
        epochs,
        train_smooth,
        color="#1f77b4",
        linewidth=2.5,
        label="Train loss (EMA)",
    )
    plt.plot(
        epochs,
        val_smooth,
        color="#ff7f0e",
        linewidth=2.5,
        label="Validation loss (EMA)",
    )
    plt.scatter(
        [best_row["epoch"]],
        [best_row["val_loss"]],
        color="#d62728",
        s=46,
        zorder=5,
        label=f"Best val @ epoch {best_row['epoch']}",
    )
    plt.axvline(
        best_row["epoch"],
        color="#d62728",
        linestyle="--",
        linewidth=1.1,
        alpha=0.55,
    )
    if stop_epoch != best_row["epoch"]:
        plt.axvline(
            stop_epoch,
            color="#555555",
            linestyle=":",
            linewidth=1.1,
            alpha=0.60,
            label=f"Stopped @ epoch {stop_epoch}",
        )

    low = min(train_loss + val_loss)
    high = max(train_loss + val_loss)
    padding = max((high - low) * 0.12, 0.02)
    plt.ylim(max(0.0, low - padding), high + padding)
    plt.xlabel("Epoch")
    plt.ylabel("Cross entropy loss")
    plt.title("CNN Training Loss With Validation Early Stopping")
    plt.legend(loc="upper right", fontsize=8)
    plt.grid(alpha=0.25)
    plt.xticks(epochs if len(epochs) <= 20 else epochs[::2])
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def write_predictions(names, y_true, y_score, threshold: float, output_path: Path):
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image", "true_label", "prob_quality_bad", "pred_label"])
        for name, label, score in zip(names, y_true.tolist(), y_score.tolist()):
            writer.writerow([name, int(label), float(score), int(score >= threshold)])


def ema_smooth(values, alpha: float = 0.35):
    smoothed = []
    last = None
    for value in values:
        last = value if last is None else alpha * value + (1.0 - alpha) * last
        smoothed.append(last)
    return smoothed


def label_counts(frame: pd.DataFrame) -> dict[str, int]:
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


def threshold_source_predictions(train_predictions, val_predictions, mode: str):
    if mode == "train_youden":
        return train_predictions
    return val_predictions


def run_split_experiment(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    eval_frame: pd.DataFrame,
    image_dir: Path,
    config: ExperimentConfig,
    output_dir: Path,
    seed: int,
    eval_name: str,
    progress_prefix: str = "",
):
    output_dir.mkdir(parents=True, exist_ok=True)

    train_transform, eval_transform = build_transforms(config.image_size)
    train_loader = make_loader(
        train_frame,
        image_dir,
        train_transform,
        config.batch_size,
        shuffle=True,
        weighted_sampler=config.use_weighted_sampler,
        num_workers=config.num_workers,
        seed=seed,
    )
    train_eval_loader = make_loader(
        train_frame,
        image_dir,
        eval_transform,
        config.batch_size,
        shuffle=False,
        weighted_sampler=False,
        num_workers=config.num_workers,
        seed=seed + 1,
    )
    val_loader = make_loader(
        val_frame,
        image_dir,
        eval_transform,
        config.batch_size,
        shuffle=False,
        weighted_sampler=False,
        num_workers=config.num_workers,
        seed=seed + 2,
    )
    eval_loader = make_loader(
        eval_frame,
        image_dir,
        eval_transform,
        config.batch_size,
        shuffle=False,
        weighted_sampler=False,
        num_workers=config.num_workers,
        seed=seed + 3,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallIqaCNN().to(device)
    class_weights = (
        class_weight_tensor(train_frame, device) if config.use_class_weights else None
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )

    history = []
    best_val_loss = math.inf
    best_state = None
    stale_epochs = 0
    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_snapshot = collect_predictions(model, val_loader, device)
        val_loss = float(val_snapshot["loss"])
        scheduler.step(val_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": val_loss,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if val_loss < best_val_loss - config.min_delta:
            best_val_loss = val_loss
            stale_epochs = 0
            best_state = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "config": asdict(config),
                "epoch": epoch,
                "val_loss": best_val_loss,
            }
        else:
            stale_epochs += 1
        print(
            f"{progress_prefix}Epoch {epoch:03d}/{config.epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )
        if config.early_stop_patience > 0 and stale_epochs >= config.early_stop_patience:
            print(
                f"{progress_prefix}Early stopping at epoch {epoch}; "
                f"best validation loss {best_val_loss:.4f}."
            )
            break

    if best_state is not None:
        torch.save(best_state, output_dir / "best_model.pt")
        model.load_state_dict(best_state["model_state_dict"])

    train_predictions = collect_predictions(model, train_eval_loader, device)
    val_predictions = collect_predictions(model, val_loader, device)
    eval_predictions = collect_predictions(model, eval_loader, device)
    source = threshold_source_predictions(
        train_predictions, val_predictions, config.threshold_mode
    )
    threshold = choose_threshold(
        source["y_true"], source["y_score"], config.threshold_mode
    )
    train_metrics = metric_dict(
        train_predictions["y_true"], train_predictions["y_score"], threshold
    )
    val_metrics = metric_dict(
        val_predictions["y_true"], val_predictions["y_score"], threshold
    )
    eval_metrics = metric_dict(
        eval_predictions["y_true"], eval_predictions["y_score"], threshold
    )

    metrics = {
        "config": asdict(config),
        "device": str(device),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "label_meaning": {"0": "quality good", "1": "quality bad"},
        "train_counts": label_counts(train_frame),
        "val_counts": label_counts(val_frame),
        f"{eval_name.lower()}_counts": label_counts(eval_frame),
        "class_weights": None
        if class_weights is None
        else [float(x) for x in class_weights.detach().cpu().tolist()],
        "history": history,
        "best_epoch": None if best_state is None else int(best_state["epoch"]),
        "epochs_ran": len(history),
        "threshold_source": "train" if config.threshold_mode == "train_youden" else "validation",
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        f"{eval_name.lower()}_metrics": eval_metrics,
    }

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_predictions(
        eval_predictions["names"],
        eval_predictions["y_true"],
        eval_predictions["y_score"],
        threshold,
        output_dir / "predictions.csv",
    )
    save_roc_curve(
        eval_predictions["y_true"],
        eval_predictions["y_score"],
        output_dir / "roc_curve.png",
    )
    save_loss_curve(history, output_dir / "loss_curve.png")

    return {
        "metrics": metrics,
        "threshold": threshold,
        "train_predictions": train_predictions,
        "val_predictions": val_predictions,
        "eval_predictions": eval_predictions,
        "history": history,
    }


def metric_table_row(split: str, metrics: dict):
    cm = metrics["confusion_matrix"]
    return (
        f"| {split} | {metrics['accuracy']:.4f} | {metrics['auc']:.4f} | "
        f"{metrics['sensitivity_recall']:.4f} | {metrics['specificity']:.4f} | "
        f"{cm['tn']} | {cm['fp']} | {cm['fn']} | {cm['tp']} |"
    )


def write_holdout_summary(
    config,
    train_counts,
    val_counts,
    test_counts,
    train_metrics,
    val_metrics,
    test_metrics,
    best_epoch,
    epochs_ran,
    output_path,
):
    lines = [
        "# UWF Image Quality CNN Experiment",
        "",
        "## Task",
        "",
        "Binary image quality assessment for ultra-widefield fundus images. Label `1` is the positive class and means poor image quality; label `0` means good image quality.",
        "",
        "## Data Split",
        "",
        f"- Train+validation:test split: {1 - config.test_size:.2f}:{config.test_size:.2f}",
        f"- Validation fraction inside train+validation: {config.val_size:.2f}",
        f"- Train labels: {train_counts}",
        f"- Validation labels: {val_counts}",
        f"- Test labels: {test_counts}",
        "",
        "## Model And Training",
        "",
        "- Model: 3-convolution CNN with group normalization, max pooling, adaptive average pooling, dropout, and a 2-class output layer.",
        f"- Image size: {config.image_size}x{config.image_size}",
        f"- Maximum epochs: {config.epochs}",
        f"- Batch size: {config.batch_size}",
        f"- Optimizer: AdamW, learning rate {config.learning_rate}, weight decay {config.weight_decay}",
        f"- LR scheduler: ReduceLROnPlateau on validation loss, factor 0.5, patience 3.",
        f"- Early stopping patience: {config.early_stop_patience}, min delta {config.min_delta}",
        f"- Best epoch / epochs run: {best_epoch} / {epochs_ran}",
        f"- Weighted sampler: {config.use_weighted_sampler}",
        f"- Class-weighted loss: {config.use_class_weights}",
        f"- Threshold mode: {config.threshold_mode}; selected threshold = {test_metrics['threshold']:.6f}",
        "- Checkpoint selection: lowest validation loss.",
        "",
        "## Final Metrics",
        "",
        "| Split | ACC | AUC | Sensitivity/Recall | Specificity | TN | FP | FN | TP |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        metric_table_row("Train", train_metrics),
        metric_table_row("Validation", val_metrics),
        metric_table_row("Test", test_metrics),
        "",
        "## Output Files",
        "",
        "- `metrics.json`: machine-readable metrics and configuration.",
        "- `predictions.csv`: test-set probabilities and predicted labels.",
        "- `roc_curve.png`: ROC curve for the test set.",
        "- `loss_curve.png`: train/validation loss by epoch.",
        "- `best_model.pt`: model checkpoint with the lowest validation loss observed during training.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_holdout_experiment(frame, image_dir, config, output_dir):
    train_val_frame, test_frame = train_test_split(
        frame,
        test_size=config.test_size,
        stratify=frame[LABEL_COL],
        random_state=config.seed,
    )
    train_frame, val_frame = split_train_validation(
        train_val_frame, config.val_size, config.seed + 17
    )
    test_frame = test_frame.reset_index(drop=True)

    train_frame.to_csv(output_dir / "train_split.csv", index=False)
    val_frame.to_csv(output_dir / "val_split.csv", index=False)
    test_frame.to_csv(output_dir / "test_split.csv", index=False)

    result = run_split_experiment(
        train_frame,
        val_frame,
        test_frame,
        image_dir,
        config,
        output_dir,
        config.seed,
        "test",
    )
    metrics = result["metrics"]
    write_holdout_summary(
        config,
        metrics["train_counts"],
        metrics["val_counts"],
        metrics["test_counts"],
        metrics["train_metrics"],
        metrics["val_metrics"],
        metrics["test_metrics"],
        metrics["best_epoch"],
        metrics["epochs_ran"],
        output_dir / "experiment_summary.md",
    )

    print("\nFinal test metrics")
    print(json.dumps(metrics["test_metrics"], ensure_ascii=False, indent=2))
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
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_cv_summary(config, fold_metrics, pooled_metrics, cv_mean, cv_std, output_path):
    lines = [
        "# UWF Image Quality CNN Cross-Validation",
        "",
        "## Protocol",
        "",
        f"- Outer folds: stratified {config.cv_folds}-fold cross-validation.",
        f"- Inner validation fraction inside each outer training partition: {config.val_size:.2f}.",
        "- Checkpoint selection: lowest inner-validation loss.",
        f"- LR scheduler: ReduceLROnPlateau on validation loss; early stopping patience {config.early_stop_patience}.",
        f"- Threshold mode: {config.threshold_mode}.",
        "- Out-of-fold predictions are used for pooled ACC, AUC, Sensitivity/Recall, Specificity, and ROC.",
        "",
        "## Fold Metrics",
        "",
        "| Fold | ACC | AUC | Sensitivity/Recall | Specificity | TN | FP | FN | TP | Threshold |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in fold_metrics:
        cm = row["metrics"]["confusion_matrix"]
        metrics = row["metrics"]
        lines.append(
            f"| {row['fold']} | {metrics['accuracy']:.4f} | {metrics['auc']:.4f} | "
            f"{metrics['sensitivity_recall']:.4f} | {metrics['specificity']:.4f} | "
            f"{cm['tn']} | {cm['fp']} | {cm['fn']} | {cm['tp']} | {metrics['threshold']:.6f} |"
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
            f"| {label} | {cv_mean[key]:.4f} | {cv_std[key]:.4f} | {pooled_metrics[key]:.4f} |"
        )
    cm = pooled_metrics["confusion_matrix"]
    lines.extend(
        [
            "",
            f"- Pooled confusion matrix: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}.",
            "",
            "## Output Files",
            "",
            "- `cv_metrics.json`: fold metrics, aggregate metrics, and configuration.",
            "- `cv_predictions.csv`: one out-of-fold prediction for every labelled image.",
            "- `cv_roc_curve.png`: ROC curve from pooled out-of-fold probabilities.",
            "- `fold_XX/`: per-fold splits, checkpoint, metrics, predictions, ROC, and loss curve.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_cross_validation(frame, image_dir, config, output_dir):
    if config.cv_folds < 2:
        raise ValueError("--cv-folds must be at least 2 for cross-validation.")
    min_class_count = int(frame[LABEL_COL].value_counts().min())
    if config.cv_folds > min_class_count:
        raise ValueError(
            f"--cv-folds={config.cv_folds} exceeds the minority class count {min_class_count}."
        )

    splitter = StratifiedKFold(
        n_splits=config.cv_folds, shuffle=True, random_state=config.seed
    )
    fold_metrics = []
    cv_prediction_rows = []
    all_true = []
    all_score = []
    all_pred = []

    for fold, (train_val_idx, eval_idx) in enumerate(
        splitter.split(frame[IMAGE_COL], frame[LABEL_COL]), start=1
    ):
        fold_dir = output_dir / f"fold_{fold:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        fold_train_val = frame.iloc[train_val_idx].reset_index(drop=True)
        fold_eval = frame.iloc[eval_idx].reset_index(drop=True)
        fold_train, fold_val = split_train_validation(
            fold_train_val, config.val_size, config.seed + 1000 + fold
        )

        fold_train.to_csv(fold_dir / "train_split.csv", index=False)
        fold_val.to_csv(fold_dir / "val_split.csv", index=False)
        fold_eval.to_csv(fold_dir / "eval_split.csv", index=False)

        print(f"\n===== CV fold {fold}/{config.cv_folds} =====")
        result = run_split_experiment(
            fold_train,
            fold_val,
            fold_eval,
            image_dir,
            config,
            fold_dir,
            config.seed + fold * 100,
            "eval",
            progress_prefix=f"[fold {fold}] ",
        )
        metrics = result["metrics"]["eval_metrics"]
        threshold = result["threshold"]
        predictions = result["eval_predictions"]
        y_pred = (predictions["y_score"] >= threshold).astype(int)

        fold_metrics.append(
            {
                "fold": fold,
                "train_counts": label_counts(fold_train),
                "val_counts": label_counts(fold_val),
                "eval_counts": label_counts(fold_eval),
                "best_epoch": result["metrics"]["best_epoch"],
                "metrics": metrics,
            }
        )
        for name, true_label, score, pred_label in zip(
            predictions["names"],
            predictions["y_true"].tolist(),
            predictions["y_score"].tolist(),
            y_pred.tolist(),
        ):
            cv_prediction_rows.append(
                {
                    "fold": fold,
                    "image": name,
                    "true_label": int(true_label),
                    "prob_quality_bad": float(score),
                    "pred_label": int(pred_label),
                    "fold_threshold": float(threshold),
                }
            )
        all_true.extend(predictions["y_true"].tolist())
        all_score.extend(predictions["y_score"].tolist())
        all_pred.extend(y_pred.tolist())

    all_true_array = np.asarray(all_true, dtype=np.int64)
    all_score_array = np.asarray(all_score, dtype=np.float64)
    all_pred_array = np.asarray(all_pred, dtype=np.int64)
    pooled_metrics = metric_dict_from_predictions(
        all_true_array, all_score_array, all_pred_array, threshold=None
    )
    metric_keys = ["accuracy", "auc", "sensitivity_recall", "specificity"]
    cv_mean = {
        key: float(np.nanmean([row["metrics"][key] for row in fold_metrics]))
        for key in metric_keys
    }
    cv_std = {
        key: float(np.nanstd([row["metrics"][key] for row in fold_metrics], ddof=1))
        for key in metric_keys
    }

    write_cv_predictions(cv_prediction_rows, output_dir / "cv_predictions.csv")
    save_roc_curve(all_true_array, all_score_array, output_dir / "cv_roc_curve.png")
    cv_metrics = {
        "config": asdict(config),
        "label_meaning": {"0": "quality good", "1": "quality bad"},
        "fold_metrics": fold_metrics,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "pooled_out_of_fold_metrics": pooled_metrics,
    }
    (output_dir / "cv_metrics.json").write_text(
        json.dumps(cv_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_cv_summary(
        config,
        fold_metrics,
        pooled_metrics,
        cv_mean,
        cv_std,
        output_dir / "cv_summary.md",
    )

    print("\nCross-validation pooled out-of-fold metrics")
    print(json.dumps(pooled_metrics, ensure_ascii=False, indent=2))
    print(f"\nCV outputs saved to: {output_dir}")


def main():
    args = parse_args()
    seed_everything(args.seed)

    image_dir = args.data_dir.resolve()
    label_csv = args.label_csv.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = ExperimentConfig(
        data_dir=str(image_dir),
        label_csv=str(label_csv),
        output_dir=str(output_dir),
        image_size=args.image_size,
        test_size=args.test_size,
        val_size=args.val_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        early_stop_patience=args.early_stop_patience,
        min_delta=args.min_delta,
        use_weighted_sampler=args.weighted_sampler,
        use_class_weights=not args.no_class_weights,
        num_workers=args.num_workers,
        threshold_mode=args.threshold_mode,
        cv_folds=args.cv_folds,
    )

    frame = read_labels(label_csv, image_dir)
    if config.cv_folds > 1:
        run_cross_validation(frame, image_dir, config, output_dir)
    else:
        run_holdout_experiment(frame, image_dir, config, output_dir)


if __name__ == "__main__":
    main()
