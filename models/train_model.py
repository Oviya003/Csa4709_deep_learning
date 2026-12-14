"""
Model Training Pipeline for RESTORE AI
Trains the Convolutional Autoencoder on paired synthetic damaged and clean images.

Steps 1 to 9:
1. Load dataset containing clean images.
2. Preprocess images by resizing and normalizing them.
3. Generate synthetic damaged versions (Gaussian noise, Gaussian blur, scratches).
4. Create paired training samples (Input: Damaged, Target: Clean).
5. Train CNN-based Convolutional Autoencoder.
6. Use TensorFlow/Keras, Adam optimizer, MSE loss, Backpropagation, Loss monitoring.
7. Save the trained model in models/saved_model directory.
8. Save training configuration and model metadata.
9. Verify that the saved model can be loaded successfully.
"""

import argparse
import sys
import json
import time
from pathlib import Path
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DATASET_ORIGINAL_DIR,
    DATASET_DAMAGED_DIR,
    SAVED_MODEL_DIR,
    MODEL_WEIGHTS_PATH,
    MODEL_HISTORY_PATH,
    DEFAULT_EPOCHS,
    DEFAULT_BATCH_SIZE,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    IMAGE_CHANNELS
)
from modules.preprocessing import ImagePreprocessor
from modules.restoration import DeepRestorationEngine
from models.autoencoder import (
    build_convolutional_autoencoder,
    compile_autoencoder,
    save_trained_model,
    load_trained_model
)


def run_training_pipeline(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    samples_per_image: int = 6,
    max_images: int | None = None
):
    print("=" * 70)
    print("  RESTORE AI – MODEL TRAINING WORKFLOW (OFFLINE PIPELINE)")
    print("  Deep Generative Learning for Damaged Image Restoration")
    print("=" * 70)

    # Step 1: Load clean dataset images
    print("\n[Step 1/9] Scanning clean image dataset...")
    clean_files = list(DATASET_ORIGINAL_DIR.glob("*.png")) + list(DATASET_ORIGINAL_DIR.glob("*.jpg"))
    print(f"  Found {len(clean_files)} clean source images in {DATASET_ORIGINAL_DIR}")
    if not clean_files:
        raise FileNotFoundError(f"No clean images found in {DATASET_ORIGINAL_DIR}.")

    # Steps 2, 3, 4: Preprocess, synthesize damage, and build paired samples
    print("\n[Step 2/9 & 3/9] Preprocessing and synthesizing damages (Noise, Blur, Scratches)...")
    print("\n[Step 4/9] Constructing paired training arrays (Input: Damaged, Target: Clean)...")
    X_train, y_train, X_val, y_val = ImagePreprocessor.create_paired_dataset(
        clean_dir=DATASET_ORIGINAL_DIR,
        damaged_dir=DATASET_DAMAGED_DIR,
        samples_per_image=samples_per_image,
        val_split=0.2,
        max_images=max_images
    )

    print(f"  Paired Dataset Successfully Generated:")
    print(f"  - Training Pairs:   {len(X_train)} samples | Shape: {X_train.shape[1:]}")
    print(f"  - Validation Pairs: {len(X_val)} samples | Shape: {X_val.shape[1:]}")

    # Step 5 & 6: Train CNN Autoencoder with Adam and MSE loss
    print("\n[Step 5/9] Instantiating CNN-based Residual Convolutional Autoencoder...")
    model = build_convolutional_autoencoder(input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS))
    model = compile_autoencoder(model)

    print(f"  Model Architecture: {model.name}")
    print(f"  Trainable Parameters: {model.count_params():,}")

    print("\n[Step 6/9] Training model via Backpropagation (Adam Optimizer, Hybrid L1+SSIM Loss)...")
    start_time = time.time()

    import tensorflow as tf
    SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1
        )
    ]

    fit_history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    training_duration = time.time() - start_time
    print(f"  Training finished in {training_duration:.2f} seconds.")

    # Step 7: Save trained model
    print(f"\n[Step 7/9] Saving trained model weights to: {MODEL_WEIGHTS_PATH}...")
    history_dict = {
        "loss": [float(x) for x in fit_history.history["loss"]],
        "val_loss": [float(x) for x in fit_history.history.get("val_loss", [])],
        "mae": [float(x) for x in fit_history.history.get("mae", [])],
        "val_mae": [float(x) for x in fit_history.history.get("val_mae", [])],
        "epochs": len(fit_history.history["loss"]),
        "batch_size": batch_size,
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "training_time_sec": round(training_duration, 2)
    }
    save_trained_model(
        model=model,
        history_dict=history_dict,
        weights_path=MODEL_WEIGHTS_PATH,
        history_path=MODEL_HISTORY_PATH
    )
    print("  Model weights successfully saved!")

    # Step 8: Save training configuration and model metadata
    print("\n[Step 8/9] Saving training configuration & metadata...")
    metadata_path = SAVED_MODEL_DIR / "model_metadata.json"
    val_losses = fit_history.history.get("val_loss", [0.0])
    metadata = {
        "model_name": "RESTORE_AI_ResidualAutoencoder",
        "architecture": "CNN Convolutional Autoencoder with U-Net Skip Connections",
        "total_parameters": model.count_params(),
        "input_dimensions": [IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS],
        "optimizer": "Adam (initial_lr=0.001, ReduceLROnPlateau)",
        "loss_function": "Hybrid L1 + SSIM Loss (0.7*MAE + 0.3*(1-SSIM))",
        "epochs_trained": len(fit_history.history["loss"]),
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "final_train_loss": float(fit_history.history["loss"][-1]),
        "best_val_loss": float(min(val_losses)),
        "final_val_loss": float(val_losses[-1]),
        "training_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Metadata saved to: {metadata_path}")

    # Step 9: Verify saved model loads successfully
    print("\n[Step 9/9] Verifying saved model can be loaded for subsequent inferences...")
    verified_model = load_trained_model(MODEL_WEIGHTS_PATH)
    assert verified_model is not None, "Verification failed: Model could not be loaded!"
    assert verified_model.input_shape == (None, IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)
    print("  Verification Succeeded: Model loads cleanly and is 100% ready for user inference!")

    print("\n" + "=" * 70)
    print("  MODEL TRAINING WORKFLOW COMPLETE!")
    print("  The trained model will be loaded automatically during user restoration.")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RESTORE AI - Model Training Workflow")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--samples_per_image", type=int, default=6, help="Variations per clean image")
    args = parser.parse_args()

    run_training_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        samples_per_image=args.samples_per_image
    )

