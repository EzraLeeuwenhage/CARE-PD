"""Label metrics of the joint model: scores of generated vs. true severity labels and their summary figures."""

import re

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)


def compute_label_diagnostics(y_true, y_pred, y_prob=None, num_classes=4, prefix="label_metrics"):
    """Computes multi-class severity prediction diagnostics beyond accuracy.

    Overall: accuracy, balanced accuracy, macro/weighted F1, quadratic weighted kappa (ordinal),
    mean absolute class error, macro one-vs-rest ROC AUC (from y_prob).
    Per class: precision, recall, F1, support, TP/FP/FN/TN and one-vs-rest ROC AUC.
    Classes absent from y_true get no AUC / recall entries (undefined).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    labels = list(range(num_classes))
    if len(y_true) == 0:
        return {}

    # Macro F1 over classes occurring in GT or predictions (absent classes would add a spurious F1 of 0)
    present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    metrics = {
        f"{prefix}/accuracy": float(np.mean(y_true == y_pred)),
        f"{prefix}/balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        f"{prefix}/macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        f"{prefix}/weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        f"{prefix}/mean_abs_class_error": float(np.mean(np.abs(y_true - y_pred))),
    }
    if len(np.unique(np.concatenate([y_true, y_pred]))) > 1:
        metrics[f"{prefix}/quadratic_kappa"] = float(
            cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")
        )

    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    n_total = cm.sum()
    for c in labels:
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)
        metrics[f"{prefix}/class_{c}_TP"] = tp
        metrics[f"{prefix}/class_{c}_FP"] = fp
        metrics[f"{prefix}/class_{c}_FN"] = fn
        metrics[f"{prefix}/class_{c}_TN"] = int(n_total - tp - fp - fn)
        metrics[f"{prefix}/class_{c}_precision"] = float(precision[c])
        metrics[f"{prefix}/class_{c}_support"] = int(support[c])
        if support[c] > 0:
            metrics[f"{prefix}/class_{c}_recall"] = float(recall[c])
            metrics[f"{prefix}/class_{c}_f1"] = float(f1[c])

    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=float)
        class_aucs = []
        for c in labels:
            is_pos = y_true == c
            # One-vs-rest AUC only defined if the class has both positives and negatives
            if 0 < is_pos.sum() < len(y_true):
                auc = float(roc_auc_score(is_pos.astype(int), y_prob[:, c]))
                metrics[f"{prefix}/class_{c}_roc_auc"] = auc
                class_aucs.append(auc)
        if class_aucs:
            metrics[f"{prefix}/macro_roc_auc"] = float(np.mean(class_aucs))

    return metrics


_PER_CLASS_LABEL_KEY = re.compile(r"_labels/class_\d+_")


def without_per_class_label_metrics(metrics):
    """Drops the per-class label scalars (TP/FP/FN/TN, precision, recall, F1, AUC, support).

    They stay in the saved test_metrics.json and are shown together in the label summary figure,
    so the W&B charts only carry the overall label metrics.
    """
    return {k: v for k, v in metrics.items() if not _PER_CLASS_LABEL_KEY.search(k)}


def plot_label_summary(y_true, y_pred, diagnostics, prefix, out_path, num_classes=4):
    """One figure for all label metrics: confusion matrix (left) + per-class metric heatmap (right)."""
    labels = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    columns = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC AUC")]
    table = np.array([[diagnostics.get(f"{prefix}/class_{c}_{key}", np.nan) for key, _ in columns] for c in labels])
    support = [int(diagnostics.get(f"{prefix}/class_{c}_support", 0)) for c in labels]

    fig, (ax_cm, ax_tab) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.05, 1]})

    ax_cm.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
    for i in labels:
        for j in labels:
            ax_cm.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if row_norm[i, j] > 0.55 else "black",
            )
    ax_cm.set_xticks(labels)
    ax_cm.set_yticks(labels)
    ax_cm.set_yticklabels([f"{c} (n={support[c]})" for c in labels])
    ax_cm.set_xlabel("Predicted label", fontsize=11, fontweight="bold")
    ax_cm.set_ylabel("Actual label", fontsize=11, fontweight="bold")
    ax_cm.set_title("Confusion matrix (counts, shade = row share)", fontsize=12, fontweight="bold")

    ax_tab.imshow(np.ma.masked_invalid(table), cmap="YlGn", vmin=0, vmax=1)
    for i in labels:
        for j in range(len(columns)):
            v = table[i, j]
            ax_tab.text(
                j,
                i,
                "–" if np.isnan(v) else f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="black" if np.isnan(v) or v < 0.75 else "white",
            )
    ax_tab.set_xticks(range(len(columns)))
    ax_tab.set_xticklabels([name for _, name in columns])
    ax_tab.set_yticks(labels)
    ax_tab.set_yticklabels([f"Class {c}" for c in labels])
    ax_tab.set_title("Per-class metrics", fontsize=12, fontweight="bold")

    overall = [
        ("balanced_accuracy", "Bal. acc"),
        ("macro_f1", "Macro F1"),
        ("quadratic_kappa", "QWK"),
        ("macro_roc_auc", "Macro AUC"),
        ("mean_abs_class_error", "MAE"),
    ]
    fig.suptitle(
        "  |  ".join(
            f"{name}: {diagnostics[f'{prefix}/{key}']:.2f}" for key, name in overall if f"{prefix}/{key}" in diagnostics
        ),
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_label_roc_curves(y_true, y_prob, out_path, num_classes=4):
    """Plots one-vs-rest ROC curves per severity class for the joint model's label posterior."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    plt.figure(figsize=(6, 5))
    for c in range(num_classes):
        is_pos = y_true == c
        if not (0 < is_pos.sum() < len(y_true)):
            continue
        fpr, tpr, _ = roc_curve(is_pos.astype(int), y_prob[:, c])
        auc = roc_auc_score(is_pos.astype(int), y_prob[:, c])
        plt.plot(fpr, tpr, linewidth=2, label=f"Class {c} (AUC={auc:.2f}, n={int(is_pos.sum())})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    plt.title("One-vs-Rest ROC Curves (Label Posterior)", fontsize=12, fontweight="bold")
    plt.xlabel("False Positive Rate", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate", fontsize=11, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
