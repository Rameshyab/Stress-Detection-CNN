"""
Training Script for Stress Detection CNN
Trains, evaluates, and saves the model.
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from pathlib import Path

from src.model import build_custom_cnn, build_transfer_model, compile_model
from src.preprocess import (
    load_images_from_directory,
    split_dataset,
    create_tf_dataset,
    IMAGE_SIZE_CUSTOM,
    IMAGE_SIZE_TRANSFER
)
from src.utils import (
    get_callbacks,
    plot_training_history,
    save_model_summary
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Stress Detection CNN")
    parser.add_argument("--data_dir",    type=str,   default="data/processed",  help="Dataset root directory")
    parser.add_argument("--model_type",  type=str,   default="custom",          help="Model: custom | mobilenet | resnet")
    parser.add_argument("--epochs",      type=int,   default=50,                help="Training epochs")
    parser.add_argument("--batch_size",  type=int,   default=32,                help="Batch size")
    parser.add_argument("--lr",          type=float, default=0.001,             help="Learning rate")
    parser.add_argument("--fine_tune",   action="store_true",                   help="Fine-tune transfer model")
    parser.add_argument("--output_dir",  type=str,   default="models",          help="Directory to save model")
    return parser.parse_args()


def train(args):
    print("=" * 60)
    print(f"  Stress Detection CNN — Training ({args.model_type.upper()})")
    print("=" * 60)

    # ── 1. Load Data ──────────────────────────────────────────────
    is_transfer = args.model_type in ('mobilenet', 'resnet')
    image_size = IMAGE_SIZE_TRANSFER if is_transfer else IMAGE_SIZE_CUSTOM
    grayscale = False  # always RGB for transfer; optional for custom

    X, y = load_images_from_directory(args.data_dir, image_size=image_size, grayscale=False)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = split_dataset(X, y)

    num_classes = 2
    train_ds = create_tf_dataset(X_train, y_train, batch_size=args.batch_size, augment=True)
    val_ds   = create_tf_dataset(X_val,   y_val,   batch_size=args.batch_size, augment=False)
    test_ds  = create_tf_dataset(X_test,  y_test,  batch_size=args.batch_size, augment=False)

    # ── 2. Build Model ────────────────────────────────────────────
    if args.model_type == "custom":
        input_shape = (*image_size, 3)
        model = build_custom_cnn(input_shape=input_shape, num_classes=num_classes)
        base_model = None
    else:
        input_shape = (*IMAGE_SIZE_TRANSFER, 3)
        model, base_model = build_transfer_model(
            backbone=args.model_type,
            input_shape=input_shape,
            num_classes=num_classes
        )

    model = compile_model(model, learning_rate=args.lr)
    model.summary()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_model_summary(model, output_dir / "model_summary.txt")

    # ── 3. Train (Phase 1) ────────────────────────────────────────
    callbacks = get_callbacks(
        checkpoint_path=str(output_dir / "best_model.keras"),
        log_dir="results/logs"
    )

    print(f"\n[INFO] Training Phase 1 — {args.epochs} epochs")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1
    )

    # ── 4. Fine-Tuning (Transfer only) ───────────────────────────
    if args.fine_tune and base_model is not None:
        print("\n[INFO] Fine-tuning Phase 2 — unfreezing top layers")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False

        model = compile_model(model, learning_rate=args.lr / 10)
        ft_callbacks = get_callbacks(
            checkpoint_path=str(output_dir / "best_model_finetuned.keras"),
            log_dir="results/logs_finetune"
        )
        history_ft = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs // 2,
            callbacks=ft_callbacks,
            verbose=1
        )
        plot_training_history(history_ft.history, save_path="results/training_history_finetune.png")

    # ── 5. Evaluate ───────────────────────────────────────────────
    print("\n[INFO] Evaluating on test set...")
    results = model.evaluate(test_ds, verbose=1)
    metrics = dict(zip(model.metrics_names, results))
    print("\n[RESULTS]")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # ── 6. Save Final Model ───────────────────────────────────────
    final_path = output_dir / f"stress_detector_{args.model_type}.keras"
    model.save(str(final_path))
    print(f"\n[INFO] Model saved → {final_path}")

    plot_training_history(history.history, save_path="results/training_history.png")
    print("[INFO] Training complete!")


if __name__ == "__main__":
    args = parse_args()
    train(args)
