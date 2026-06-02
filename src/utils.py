"""
Utility Functions
Callbacks, plotting, evaluation metrics, and helpers.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)
import tensorflow as tf


CLASS_NAMES = ['not_stressed', 'stressed']


# ─── Callbacks ────────────────────────────────────────────────────────────────

def get_callbacks(checkpoint_path="models/best_model.keras", log_dir="results/logs",
                  patience=10, min_lr=1e-7):
    """Return a standard set of training callbacks."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=patience // 2,
            min_lr=min_lr,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1
        ),
        tf.keras.callbacks.CSVLogger("results/training_log.csv")
    ]


# ─── Training History ─────────────────────────────────────────────────────────

def plot_training_history(history, save_path="results/training_history.png"):
    """Plot accuracy and loss curves."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history['val_accuracy'], label='Val Accuracy', linewidth=2, linestyle='--')
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    axes[1].plot(history['loss'], label='Train Loss', linewidth=2, color='tomato')
    axes[1].plot(history['val_loss'], label='Val Loss', linewidth=2, linestyle='--', color='darkorange')
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("Training History", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"[INFO] Saved training history → {save_path}")


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_model(model, test_ds, save_dir="results"):
    """
    Full evaluation: classification report, confusion matrix, ROC curve.

    Args:
        model: Trained Keras model
        test_ds: tf.data.Dataset with (X, y_onehot) batches
        save_dir: Directory to save plots
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    y_true, y_pred_prob = [], []

    for X_batch, y_batch in test_ds:
        preds = model.predict(X_batch, verbose=0)
        y_pred_prob.extend(preds)
        y_true.extend(np.argmax(y_batch.numpy(), axis=1))

    y_true = np.array(y_true)
    y_pred_prob = np.array(y_pred_prob)
    y_pred = np.argmax(y_pred_prob, axis=1)

    # Classification Report
    print("\n[CLASSIFICATION REPORT]")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    # Confusion Matrix
    _plot_confusion_matrix(y_true, y_pred, save_path=f"{save_dir}/confusion_matrix.png")

    # ROC Curve
    _plot_roc_curve(y_true, y_pred_prob[:, 1], save_path=f"{save_dir}/roc_curve.png")

    # Precision-Recall Curve
    _plot_pr_curve(y_true, y_pred_prob[:, 1], save_path=f"{save_dir}/pr_curve.png")


def _plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                linewidths=0.5)
    plt.title("Confusion Matrix", fontsize=14, fontweight='bold')
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"[INFO] Saved confusion matrix → {save_path}")


def _plot_roc_curve(y_true, y_scores, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
    plt.xlim([0, 1])
    plt.ylim([0, 1.02])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve — Stress Detection', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"[INFO] Saved ROC curve → {save_path}")


def _plot_pr_curve(y_true, y_scores, save_path):
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recall, precision)

    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, color='purple', lw=2,
             label=f'PR curve (AUC = {pr_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"[INFO] Saved PR curve → {save_path}")


# ─── Model Summary ────────────────────────────────────────────────────────────

def save_model_summary(model, path):
    """Save model summary to a text file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))
    print(f"[INFO] Model summary saved → {path}")
