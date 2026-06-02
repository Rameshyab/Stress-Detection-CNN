"""
Stress Detection CNN Model
Uses facial expression images to classify stress levels.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import MobileNetV2, ResNet50V2


def build_custom_cnn(input_shape=(48, 48, 3), num_classes=2):
    """
    Build a custom CNN for stress detection from facial images.

    Args:
        input_shape: Shape of input images (H, W, C)
        num_classes: Number of output classes (2 = stressed/not-stressed)

    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                      input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.4),

        # Classifier Head
        layers.Flatten(),
        layers.Dense(256, activation='relu',
                     kernel_regularizer=regularizers.l2(0.001)),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ], name="StressDetectionCNN")

    return model


def build_transfer_model(backbone='mobilenet', input_shape=(224, 224, 3), num_classes=2):
    """
    Build a transfer learning model using pretrained backbones.

    Args:
        backbone: 'mobilenet' or 'resnet'
        input_shape: Input image shape
        num_classes: Number of output classes

    Returns:
        Compiled Keras model
    """
    if backbone == 'mobilenet':
        base_model = MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet'
        )
    elif backbone == 'resnet':
        base_model = ResNet50V2(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet'
        )
    else:
        raise ValueError(f"Unknown backbone: {backbone}. Choose 'mobilenet' or 'resnet'.")

    # Freeze base model layers
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs, outputs, name=f"StressDetection_{backbone.capitalize()}")
    return model, base_model


def compile_model(model, learning_rate=0.001):
    """Compile model with Adam optimizer."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy',
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall'),
                 tf.keras.metrics.AUC(name='auc')]
    )
    return model


if __name__ == "__main__":
    # Quick test
    model = build_custom_cnn()
    compile_model(model)
    model.summary()
