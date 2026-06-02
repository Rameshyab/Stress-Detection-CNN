"""
Data Preprocessing and Augmentation Pipeline
Handles loading, augmenting, and splitting facial expression datasets.
"""

import os
import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt


# ─── Constants ────────────────────────────────────────────────────────────────
CLASS_NAMES = ['not_stressed', 'stressed']
IMAGE_SIZE_CUSTOM = (48, 48)
IMAGE_SIZE_TRANSFER = (224, 224)


# ─── Dataset Loaders ──────────────────────────────────────────────────────────

def load_images_from_directory(data_dir, image_size=(48, 48), grayscale=False):
    """
    Load images and labels from a directory structured as:
        data_dir/
            not_stressed/  (class 0)
            stressed/      (class 1)

    Args:
        data_dir: Path to dataset root
        image_size: Tuple (H, W) to resize images
        grayscale: If True, load as grayscale and expand dims

    Returns:
        X (np.array), y (np.array)
    """
    X, y = [], []
    data_dir = Path(data_dir)

    for label, class_name in enumerate(CLASS_NAMES):
        class_path = data_dir / class_name
        if not class_path.exists():
            print(f"[WARNING] Class folder not found: {class_path}")
            continue

        image_files = list(class_path.glob("*.jpg")) + \
                      list(class_path.glob("*.jpeg")) + \
                      list(class_path.glob("*.png"))

        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            if grayscale:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                img = cv2.resize(img, image_size)
                img = np.expand_dims(img, axis=-1)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, image_size)
            X.append(img)
            y.append(label)

    X = np.array(X, dtype='float32') / 255.0
    y = np.array(y)
    print(f"[INFO] Loaded {len(X)} images | Stressed: {sum(y==1)} | Not Stressed: {sum(y==0)}")
    return X, y


def split_dataset(X, y, val_size=0.15, test_size=0.15, seed=42):
    """Split dataset into train/val/test sets."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(val_size + test_size), random_state=seed, stratify=y
    )
    split_ratio = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=split_ratio, random_state=seed, stratify=y_temp
    )
    print(f"[INFO] Split → Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


# ─── Augmentation ─────────────────────────────────────────────────────────────

def get_augmentation_generator(rotation=15, zoom=0.1, flip=True):
    """Return a Keras ImageDataGenerator with augmentation."""
    return ImageDataGenerator(
        rotation_range=rotation,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=zoom,
        horizontal_flip=flip,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )


def create_tf_dataset(X, y, batch_size=32, augment=False, shuffle=True):
    """
    Create a tf.data.Dataset from numpy arrays.

    Args:
        X: Images array (N, H, W, C)
        y: Labels (one-hot encoded)
        batch_size: Batch size
        augment: Apply data augmentation
        shuffle: Shuffle dataset

    Returns:
        tf.data.Dataset
    """
    num_classes = y.shape[-1] if len(y.shape) > 1 else len(CLASS_NAMES)
    y_onehot = tf.keras.utils.to_categorical(y, num_classes) if len(y.shape) == 1 else y

    dataset = tf.data.Dataset.from_tensor_slices((X, y_onehot))

    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(X), seed=42)

    if augment:
        def augment_fn(image, label):
            image = tf.image.random_flip_left_right(image)
            image = tf.image.random_brightness(image, max_delta=0.2)
            image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
            image = tf.image.rot90(image, k=tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32))
            return image, label
        dataset = dataset.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset


# ─── Visualization ────────────────────────────────────────────────────────────

def visualize_samples(X, y, n=10, save_path=None):
    """Display a grid of sample images with labels."""
    fig, axes = plt.subplots(2, n // 2, figsize=(16, 6))
    axes = axes.flatten()
    indices = np.random.choice(len(X), n, replace=False)

    for i, idx in enumerate(indices):
        axes[i].imshow(X[idx].squeeze(), cmap='gray' if X[idx].shape[-1] == 1 else None)
        axes[i].set_title(CLASS_NAMES[int(y[idx])], fontsize=10)
        axes[i].axis('off')

    plt.suptitle("Sample Images", fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_class_distribution(y, save_path=None):
    """Plot class distribution bar chart."""
    counts = [sum(y == i) for i in range(len(CLASS_NAMES))]
    plt.figure(figsize=(6, 4))
    bars = plt.bar(CLASS_NAMES, counts, color=['#4CAF50', '#F44336'], edgecolor='black')
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 str(count), ha='center', va='bottom', fontweight='bold')
    plt.title("Class Distribution")
    plt.ylabel("Count")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


# ─── Face Detection Preprocessing ─────────────────────────────────────────────

def extract_face(image_path, target_size=(48, 48)):
    """
    Detect and crop the largest face from an image using OpenCV Haar Cascade.

    Args:
        image_path: Path to input image
        target_size: Output face crop size

    Returns:
        Cropped and resized face image, or None if no face found
    """
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)

    img = cv2.imread(str(image_path))
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) == 0:
        return None

    # Use the largest detected face
    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    x, y, w, h = faces[0]
    face = img[y:y+h, x:x+w]
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = cv2.resize(face, target_size)
    return face


if __name__ == "__main__":
    print("[INFO] Preprocessing module ready.")
    print(f"[INFO] Classes: {CLASS_NAMES}")
