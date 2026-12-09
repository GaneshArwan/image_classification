"""Model evaluation, calibration metrics, and confusion matrix plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch
from torch.utils.data import DataLoader

from src.schemas import EvaluationReport


def _compute_roc_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
) -> float | None:
    unique_labels = np.unique(y_true)
    if len(unique_labels) < 2:
        return None
    try:
        if num_classes == 2:
            return float(roc_auc_score(y_true, y_prob[:, 1]))
        if len(unique_labels) == num_classes:
            return float(
                roc_auc_score(
                    y_true, y_prob, multi_class="ovr", average="macro"
                )
            )
        return None
    except ValueError:
        return None


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute top-label Expected Calibration Error (ECE) over equal bins."""
    confidences = y_prob.max(axis=1)
    predictions = y_prob.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_true)
    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(mask.sum())
        if count > 0:
            bin_acc = float(accuracies[mask].mean())
            bin_conf = float(confidences[mask].mean())
            ece += (count / n_total) * abs(bin_acc - bin_conf)
    return float(min(1.0, max(0.0, ece)))


def compute_multiclass_brier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int,
) -> float:
    """Compute multiclass Brier score (mean squared probability error)."""
    one_hot = np.eye(num_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((y_prob - one_hot) ** 2, axis=1)))


def compute_mean_entropy(y_prob: np.ndarray) -> float:
    """Compute mean predictive Shannon entropy in nats."""
    clipped = np.clip(y_prob, 1e-12, 1.0)
    entropies = -np.sum(clipped * np.log(clipped), axis=1)
    return float(np.mean(entropies))


def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader[Any],
    class_names: list[str],
    device: torch.device,
    architecture: str,
    augmented: bool,
) -> EvaluationReport:
    """Evaluate a trained classifier on a test/validation DataLoader."""
    model.eval()
    all_targets: list[int] = []
    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)
            all_probs.append(probs)
            all_preds.extend(preds.tolist())
            all_targets.extend(targets.numpy().tolist())

    if not all_probs:
        raise ValueError("Cannot evaluate on an empty dataloader.")

    y_true = np.asarray(all_targets)
    y_pred = np.asarray(all_preds)
    y_prob = np.vstack(all_probs)
    if y_prob.shape[1] != len(class_names):
        raise ValueError(
            f"Model output classes ({y_prob.shape[1]}) do not match "
            f"class_names length ({len(class_names)})."
        )

    label_indices = list(range(len(class_names)))
    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, per_class_f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=label_indices,
        average=None,
        zero_division=0,
    )
    total_support = int(np.sum(support))
    weighted_f1 = (
        float(np.sum(per_class_f1 * support) / total_support)
        if total_support > 0
        else 0.0
    )
    macro_precision = float(np.mean(precision))
    macro_recall = float(np.mean(recall))
    macro_f1 = float(np.mean(per_class_f1))
    macro_roc_auc = _compute_roc_auc(y_true, y_prob, len(class_names))
    ece = compute_ece(y_true, y_prob)
    brier_score = compute_multiclass_brier(y_true, y_prob, len(class_names))
    mean_entropy = compute_mean_entropy(y_prob)
    cm = confusion_matrix(y_true, y_pred, labels=label_indices).tolist()

    return EvaluationReport(
        architecture=architecture,
        augmented=augmented,
        accuracy=accuracy,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        macro_roc_auc=macro_roc_auc,
        ece=ece,
        brier_score=brier_score,
        mean_entropy=mean_entropy,
        per_class_f1={
            name: float(score) for name, score in zip(class_names, per_class_f1)
        },
        per_class_support={
            name: int(cnt) for name, cnt in zip(class_names, support)
        },
        confusion_matrix=cm,
        num_samples=len(y_true),
    )


def save_confusion_matrix(
    cm: list[list[int]],
    class_names: list[str],
    output_path: Path,
    normalize: bool = False,
) -> Path:
    """Render and save a labeled confusion matrix PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(cm, dtype=np.float64 if normalize else np.int64)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix),
            where=row_sums > 0,
        )

    fig_size = max(5, min(14, len(class_names) + 3))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.8))
    sns.heatmap(
        matrix,
        annot=len(class_names) <= 15,
        fmt=".2f" if normalize else "d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(
        "Normalized Confusion Matrix" if normalize else "Confusion Matrix"
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
