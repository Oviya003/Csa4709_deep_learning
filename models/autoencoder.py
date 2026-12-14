"""
Convolutional Autoencoder Architecture for RESTORE AI
Deep Generative Neural Network for Damaged Image Restoration and Reconstruction.

Encoder -> Latent Bottleneck -> Decoder -> Residual Reconstruction
Trained with Adam optimizer and Mean Squared Error (MSE) loss.
Incorporates Residual Learning (RED-Net principle) and Skip Connections (U-Net principle)
to guarantee that native image colors, spatial structures, and luminance are preserved
while noise, scratches, and blur artifacts are suppressed.
"""

import json
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses

from config import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    IMAGE_CHANNELS,
    DEFAULT_LEARNING_RATE,
    MODEL_WEIGHTS_PATH,
    MODEL_HISTORY_PATH
)


def build_convolutional_autoencoder(
    input_shape: Tuple[int, int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS),
    use_residual_connections: bool = True
) -> Model:
    """
    Builds a deep Residual Convolutional Autoencoder for image denoising, deblurring, and scratch inpainting.
    
    Uses residual learning: The network learns the degradation residual map (noise, scratches, blur offset)
    and adds it back to the input, ensuring natural colors, textures, and structures are strictly preserved.
    """
    inputs = layers.Input(shape=input_shape, name="damaged_image_input")

    # ==========================
    # ENCODER: FEATURE EXTRACTION
    # ==========================
    # Level 1: 128x128 -> 64x64
    x1 = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="enc_conv1_1")(inputs)
    x1 = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="enc_conv1_2")(x1)
    p1 = layers.MaxPooling2D((2, 2), padding="same", name="enc_pool1")(x1)

    # Level 2: 64x64 -> 32x32
    x2 = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="enc_conv2_1")(p1)
    x2 = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="enc_conv2_2")(x2)
    p2 = layers.MaxPooling2D((2, 2), padding="same", name="enc_pool2")(x2)

    # Level 3: 32x32 -> 16x16
    x3 = layers.Conv2D(256, (3, 3), padding="same", activation="relu", name="enc_conv3_1")(p2)
    p3 = layers.MaxPooling2D((2, 2), padding="same", name="enc_pool3")(x3)

    # ==========================
    # LATENT REPRESENTATION
    # ==========================
    latent = layers.Conv2D(256, (3, 3), padding="same", activation="relu", name="latent_bottleneck")(p3)

    # ==========================
    # DECODER: RECONSTRUCTION WITH SKIP CONNECTIONS
    # ==========================
    # Level 3 Up: 16x16 -> 32x32
    u3 = layers.UpSampling2D((2, 2), name="dec_upsample3")(latent)
    if use_residual_connections:
        u3 = layers.Concatenate(name="dec_concat3")([u3, x3])
    d3 = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="dec_conv3_1")(u3)

    # Level 2 Up: 32x32 -> 64x64
    u2 = layers.UpSampling2D((2, 2), name="dec_upsample2")(d3)
    if use_residual_connections:
        u2 = layers.Concatenate(name="dec_concat2")([u2, x2])
    d2 = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="dec_conv2_1")(u2)
    d2 = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="dec_conv2_2")(d2)

    # Level 1 Up: 64x64 -> 128x128
    u1 = layers.UpSampling2D((2, 2), name="dec_upsample1")(d2)
    if use_residual_connections:
        u1 = layers.Concatenate(name="dec_concat1")([u1, x1])
    d1 = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="dec_conv1_1")(u1)
    d1 = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="dec_conv1_2")(d1)

    # Residual Correction: learns delta map
    residual_delta = layers.Conv2D(3, (3, 3), padding="same", activation="tanh", name="residual_delta")(d1)

    # Global Residual Addition: Output = Input + Residual Correction
    # Clamped to [0.0, 1.0] using standard ReLU(max_value=1.0)
    restored = layers.Add(name="add_residual")([inputs, residual_delta])
    outputs = layers.ReLU(max_value=1.0, name="restored_image_output")(restored)

    model = Model(inputs=inputs, outputs=outputs, name="RESTORE_AI_ResidualAutoencoder")
    return model


@tf.keras.utils.register_keras_serializable(package="restore_ai")
def hybrid_restoration_loss(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """
    Hybrid L1 (MAE) + Structural Similarity (1 - SSIM) loss.
    Preserves crisp edges and structural fidelity far better than pure MSE.
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    l1 = tf.reduce_mean(tf.abs(y_true - y_pred))
    ssim = tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
    return 0.7 * l1 + 0.3 * (1.0 - ssim)


def compile_autoencoder(
    model: Model,
    learning_rate: float = DEFAULT_LEARNING_RATE
) -> Model:
    """
    Compiles the autoencoder using Adam optimizer and hybrid L1 + SSIM loss.
    """
    optimizer = optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss=hybrid_restoration_loss,
        metrics=["mae", "mse"]
    )
    return model


def save_trained_model(
    model: Model,
    history_dict: Optional[Dict[str, Any]] = None,
    weights_path: Path = MODEL_WEIGHTS_PATH,
    history_path: Path = MODEL_HISTORY_PATH
) -> None:
    """
    Saves model weights/architecture and training loss metrics to disk.
    """
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(weights_path))

    if history_dict is not None:
        serializable = {}
        for k, v in history_dict.items():
            if isinstance(v, list):
                serializable[k] = [float(x) for x in v]
            else:
                serializable[k] = v
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2)


def load_trained_model(weights_path: Path = MODEL_WEIGHTS_PATH) -> Optional[Model]:
    """
    Loads a saved autoencoder model from disk if available.
    """
    if not weights_path.exists():
        return None
    try:
        model = tf.keras.models.load_model(str(weights_path), safe_mode=False)
        return model
    except Exception as e:
        print(f"Error loading model from {weights_path}: {e}")
        return None


def load_training_history(history_path: Path = MODEL_HISTORY_PATH) -> Optional[Dict[str, Any]]:
    """
    Loads saved training and validation loss history.
    """
    if not history_path.exists():
        return None
    try:
        with open(history_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading training history: {e}")
        return None
