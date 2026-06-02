"""
Unit Tests for Stress Detection CNN
Run with: pytest tests/
"""

import pytest
import numpy as np
import tensorflow as tf
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model import build_custom_cnn, build_transfer_model, compile_model
from src.preprocess import create_tf_dataset, split_dataset


# ─── Model Tests ──────────────────────────────────────────────────────────────

class TestCustomCNN:
    def test_output_shape_binary(self):
        model = build_custom_cnn(input_shape=(48, 48, 3), num_classes=2)
        dummy = np.random.rand(4, 48, 48, 3).astype('float32')
        out = model(dummy, training=False)
        assert out.shape == (4, 2), f"Expected (4,2), got {out.shape}"

    def test_output_probabilities_sum_to_one(self):
        model = build_custom_cnn(input_shape=(48, 48, 3), num_classes=2)
        dummy = np.random.rand(8, 48, 48, 3).astype('float32')
        out = model(dummy, training=False).numpy()
        sums = out.sum(axis=1)
        np.testing.assert_allclose(sums, np.ones(8), atol=1e-5)

    def test_model_compiles(self):
        model = build_custom_cnn()
        compile_model(model)
        assert model.optimizer is not None

    def test_custom_num_classes(self):
        model = build_custom_cnn(num_classes=5)
        dummy = np.random.rand(2, 48, 48, 3).astype('float32')
        out = model(dummy, training=False)
        assert out.shape[-1] == 5


class TestTransferModel:
    def test_mobilenet_output_shape(self):
        model, _ = build_transfer_model(backbone='mobilenet', input_shape=(224, 224, 3), num_classes=2)
        dummy = np.random.rand(2, 224, 224, 3).astype('float32')
        out = model(dummy, training=False)
        assert out.shape == (2, 2)

    def test_invalid_backbone_raises(self):
        with pytest.raises(ValueError):
            build_transfer_model(backbone='vgg')


# ─── Preprocessing Tests ──────────────────────────────────────────────────────

class TestPreprocessing:
    def _make_data(self, n=100, image_size=(48, 48)):
        X = np.random.rand(n, *image_size, 3).astype('float32')
        y = np.random.randint(0, 2, n)
        return X, y

    def test_split_sizes(self):
        X, y = self._make_data(200)
        (X_tr, _), (X_val, _), (X_te, _) = split_dataset(X, y, val_size=0.15, test_size=0.15)
        total = len(X_tr) + len(X_val) + len(X_te)
        assert total == 200

    def test_tf_dataset_batches(self):
        X, y = self._make_data(64)
        ds = create_tf_dataset(X, y, batch_size=16, augment=False, shuffle=False)
        batches = list(ds)
        assert len(batches) == 4
        assert batches[0][0].shape[0] == 16  # batch size
        assert batches[0][1].shape[-1] == 2  # one-hot classes

    def test_augmented_dataset(self):
        X, y = self._make_data(32)
        ds = create_tf_dataset(X, y, batch_size=8, augment=True, shuffle=True)
        batch_X, batch_y = next(iter(ds))
        assert batch_X.shape[0] == 8


# ─── Inference Shape Test ─────────────────────────────────────────────────────

class TestInference:
    def test_single_image_inference(self):
        model = build_custom_cnn(input_shape=(48, 48, 3), num_classes=2)
        compile_model(model)
        img = np.random.rand(1, 48, 48, 3).astype('float32')
        pred = model.predict(img, verbose=0)
        assert pred.shape == (1, 2)
        assert abs(pred[0].sum() - 1.0) < 1e-5
