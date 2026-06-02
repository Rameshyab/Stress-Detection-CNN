"""
Evaluation Script
Loads a trained model and runs full evaluation on the test set.
"""

import argparse
import numpy as np
import tensorflow as tf
from pathlib import Path

from src.preprocess import load_images_from_directory, split_dataset, create_tf_dataset, IMAGE_SIZE_CUSTOM, IMAGE_SIZE_TRANSFER
from src.utils import evaluate_model


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Stress Detection CNN")
    parser.add_argument("--model",      type=str, required=True,        help="Path to .keras model file")
    parser.add_argument("--data_dir",   type=str, default="data/processed", help="Dataset root directory")
    parser.add_argument("--output_dir", type=str, default="results",    help="Where to save evaluation plots")
    parser.add_argument("--batch_size", type=int, default=32)
    return parser.parse_args()


def main():
    args = parse_args()

    model = tf.keras.models.load_model(args.model)
    print(f"[INFO] Loaded model: {args.model}")

    # Infer image size from model input shape
    input_shape = model.input_shape[1:3]  # (H, W)
    X, y = load_images_from_directory(args.data_dir, image_size=input_shape)
    _, _, (X_test, y_test) = split_dataset(X, y)
    test_ds = create_tf_dataset(X_test, y_test, batch_size=args.batch_size, augment=False, shuffle=False)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    evaluate_model(model, test_ds, save_dir=args.output_dir)


if __name__ == "__main__":
    main()
