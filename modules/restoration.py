"""
Deep Learning Restoration Engine for RESTORE AI
Executes genuine CNN Autoencoder inference and manages training workflows.
Supports both direct damaged image restoration and paired reference restoration.
"""

import time
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, Callable
import numpy as np
import cv2
import tensorflow as tf

from config import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    TARGET_IMAGE_SIZE,
    MODEL_WEIGHTS_PATH,
    MODEL_HISTORY_PATH,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS
)
from models.autoencoder import (
    build_convolutional_autoencoder,
    compile_autoencoder,
    save_trained_model,
    load_trained_model,
    load_training_history
)
from modules.image_preprocessing import ImagePreprocessor
from utils.image_handler import ImageHandler


class DeepRestorationEngine:
    """
    Manages model lifecycle, training, and deep learning reconstruction.
    """

    def __init__(self, weights_path: Path = MODEL_WEIGHTS_PATH):
        self.weights_path = weights_path
        self.model: Optional[tf.keras.Model] = None
        self.history: Optional[Dict[str, Any]] = None
        self._load_if_exists()

    def _load_if_exists(self) -> bool:
        """Attempts to load existing model weights and training logs."""
        if self.weights_path.exists():
            self.model = load_trained_model(self.weights_path)
            self.history = load_training_history(MODEL_HISTORY_PATH)
            return self.model is not None
        return False

    @property
    def is_model_loaded(self) -> bool:
        """Returns True if a valid model is loaded in memory."""
        return self.model is not None

    def get_model_summary(self) -> Dict[str, Any]:
        """Returns structural metrics of the autoencoder."""
        if not self.is_model_loaded:
            return {"status": "Not Trained / Not Loaded"}
        
        trainable_count = int(np.sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights]))
        total_count = self.model.count_params()
        
        return {
            "status": "Ready for Inference",
            "name": self.model.name,
            "total_parameters": total_count,
            "trainable_parameters": trainable_count,
            "input_shape": self.model.input_shape,
            "output_shape": self.model.output_shape,
            "loss_function": "Hybrid L1 + SSIM Loss",
            "optimizer": "Adam (Residual Learning)"
        }

    def _detect_and_inpaint_scratches(self, img_rgb: np.ndarray, include_specks: bool = False) -> np.ndarray:
        """
        Detects anomalous linear scratch fissures and cracks using multi-scale
        directional morphological operators, while avoiding false triggers on
        architectural lines, windows, or bright highlights. When include_specks=True,
        also targets isolated dust flecks and emulsion spots with halo-free dilation.
        """
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

        # Suppress single-pixel sensor/film grain so it doesn't trigger false detections
        denoised_base = cv2.medianBlur(gray, 3)

        # Multi-directional linear kernels to detect thin bright and dark scratches
        k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
        k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
        k_45 = np.zeros((13, 13), dtype=np.uint8)
        np.fill_diagonal(k_45, 1)
        k_135 = np.fliplr(k_45)

        th_max = np.maximum.reduce([
            cv2.morphologyEx(denoised_base, cv2.MORPH_TOPHAT, k_v),
            cv2.morphologyEx(denoised_base, cv2.MORPH_TOPHAT, k_h),
            cv2.morphologyEx(denoised_base, cv2.MORPH_TOPHAT, k_45),
            cv2.morphologyEx(denoised_base, cv2.MORPH_TOPHAT, k_135),
        ])
        bh_max = np.maximum.reduce([
            cv2.morphologyEx(denoised_base, cv2.MORPH_BLACKHAT, k_v),
            cv2.morphologyEx(denoised_base, cv2.MORPH_BLACKHAT, k_h),
            cv2.morphologyEx(denoised_base, cv2.MORPH_BLACKHAT, k_45),
            cv2.morphologyEx(denoised_base, cv2.MORPH_BLACKHAT, k_135),
        ])

        _, bright_cracks = cv2.threshold(th_max, 36 if include_specks else 42, 255, cv2.THRESH_BINARY)
        _, dark_cracks = cv2.threshold(bh_max, 42 if include_specks else 48, 255, cv2.THRESH_BINARY)
        combined_mask = cv2.bitwise_or(bright_cracks, dark_cracks)

        # Keep only genuinely elongated linear scratches
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined_mask, connectivity=8)
        clean_mask = np.zeros_like(combined_mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            w_box = stats[i, cv2.CC_STAT_WIDTH]
            h_box = stats[i, cv2.CC_STAT_HEIGHT]
            length = max(w_box, h_box)
            thickness = min(w_box, h_box)
            aspect = length / max(1, thickness)
            fill_ratio = area / max(1, w_box * h_box)

            if area < 0.05 * gray.size and length >= 14 and aspect >= 2.2 and fill_ratio < 0.55:
                clean_mask[labels == i] = 255

        if include_specks:
            med11 = cv2.medianBlur(denoised_base, 11)
            diff_med = cv2.subtract(denoised_base, med11)
            _, speck_raw = cv2.threshold(diff_med, 24, 255, cv2.THRESH_BINARY)
            num_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(speck_raw, connectivity=8)
            speck_mask = np.zeros_like(speck_raw)
            for i in range(1, num_s):
                area = st_s[i, cv2.CC_STAT_AREA]
                wb = st_s[i, cv2.CC_STAT_WIDTH]
                hb = st_s[i, cv2.CC_STAT_HEIGHT]
                aspect = max(wb, hb) / max(1, min(wb, hb))
                if (3 <= area <= 180 and max(wb, hb) <= 28) or (max(wb, hb) >= 16 and aspect >= 2.2 and area < 0.04 * gray.size):
                    speck_mask[lbl_s == i] = 255
            if (np.count_nonzero(speck_mask) / gray.size) < 0.14:
                clean_mask = cv2.bitwise_or(clean_mask, speck_mask)

        dilate_k = (5, 5) if include_specks else (3, 3)
        clean_mask = cv2.dilate(clean_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, dilate_k), iterations=1)
        crack_pixels = np.count_nonzero(clean_mask)

        # Only inpaint when genuine sparse scratches/specks are detected (25 px to 18% of image)
        if crack_pixels > 25 and (crack_pixels / gray.size) < 0.18:
            return cv2.inpaint(img_rgb, clean_mask, inpaintRadius=4 if include_specks else 3, flags=cv2.INPAINT_TELEA)
        return img_rgb

    def restore_image(
        self,
        damaged_image: np.ndarray,
        mode: str = "Auto-Restoration"
    ) -> Tuple[np.ndarray, float]:
        """
        Performs genuine deep learning restoration on a damaged image.

        Args:
            damaged_image: Input uint8 RGB image of arbitrary dimensions (H, W, 3).
            mode: Restoration mode ('Auto-Restoration', 'Noise Removal', 'Deblur', 'Scratch Inpaint').

        Returns:
            Tuple of:
                - restored_image: uint8 RGB image resized accurately back to original (H, W, 3).
                - processing_time: Time taken in seconds.
        """
        if not self.is_model_loaded:
            raise RuntimeError(
                "Restoration model is not trained or loaded. "
                "Please train the model first or load pre-existing weights."
            )

        start_time = time.perf_counter()
        orig_h, orig_w, _ = damaged_image.shape

        # Step 1: Pre-detect and resolve scratches & dust specks in Auto-Restoration and Scratch Inpaint modes
        if mode in ("Auto-Restoration", "Scratch Inpaint"):
            preprocessed = self._detect_and_inpaint_scratches(damaged_image, include_specks=True)
        else:
            preprocessed = damaged_image

        # Step 2 & 3: CNN Autoencoder Forward Inference
        # Use tiled overlapping patch inference with 2D Hann window blending for images > 128px
        if orig_h > IMAGE_HEIGHT or orig_w > IMAGE_WIDTH:
            patches, coords, original_shape = ImageHandler.extract_overlapping_patches(
                preprocessed, patch_size=IMAGE_HEIGHT, overlap=32
            )
            patches_norm = np.array(patches, dtype=np.float32) / 255.0
            restored_patches_norm = self.model.predict(patches_norm, batch_size=16, verbose=0)
            restored_patches_uint8 = [
                np.clip(p * 255.0, 0, 255).astype(np.uint8) for p in restored_patches_norm
            ]
            cnn_restored = ImageHandler.reconstruct_from_patches(
                restored_patches_uint8, coords, original_shape, patch_size=IMAGE_HEIGHT
            )
        else:
            model_input, _ = ImagePreprocessor.prepare_for_model(preprocessed, TARGET_IMAGE_SIZE)
            cnn_output = self.model.predict(model_input, verbose=0)
            cnn_restored = ImagePreprocessor.postprocess_restored(cnn_output, (orig_h, orig_w))

        # Step 4: Mode-specific refinement without blurring edges or discarding CNN color repairs
        if mode == "Deblur":
            blurred = cv2.GaussianBlur(cnn_restored, (0, 0), sigmaX=1.0)
            final_rgb = cv2.addWeighted(cnn_restored, 1.15, blurred, -0.15, 0)
        else:
            final_rgb = cnn_restored

        final_rgb = np.clip(final_rgb, 0, 255).astype(np.uint8)
        elapsed_time = time.perf_counter() - start_time
        return final_rgb, elapsed_time

    def train_autoencoder(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = DEFAULT_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        progress_callback: Optional[Callable[[int, int, float, float], None]] = None
    ) -> Dict[str, Any]:
        """
        Trains the residual convolutional autoencoder using backpropagation, Adam optimizer, and hybrid L1+SSIM loss.
        """
        self.model = build_convolutional_autoencoder(
            input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3)
        )
        self.model = compile_autoencoder(self.model)

        class UICallback(tf.keras.callbacks.Callback):
            def __init__(self, total_epochs, cb):
                super().__init__()
                self.total_epochs = total_epochs
                self.cb = cb

            def on_epoch_end(self, epoch, logs=None):
                if self.cb and logs:
                    t_loss = logs.get("loss", 0.0)
                    v_loss = logs.get("val_loss", 0.0)
                    self.cb(epoch + 1, self.total_epochs, t_loss, v_loss)

        callbacks_list = [
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=0
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=6, restore_best_weights=True, verbose=0
            ),
        ]
        if progress_callback:
            callbacks_list.append(UICallback(epochs, progress_callback))

        fit_history = self.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks_list,
            verbose=1
        )

        history_dict = {
            "loss": [float(x) for x in fit_history.history["loss"]],
            "val_loss": [float(x) for x in fit_history.history.get("val_loss", [])],
            "mae": [float(x) for x in fit_history.history.get("mae", [])],
            "val_mae": [float(x) for x in fit_history.history.get("val_mae", [])],
            "epochs": len(fit_history.history["loss"]),
            "train_samples": len(X_train),
            "val_samples": len(X_val)
        }

        save_trained_model(
            self.model,
            history_dict=history_dict,
            weights_path=self.weights_path,
            history_path=MODEL_HISTORY_PATH
        )
        self.history = history_dict

        return history_dict
