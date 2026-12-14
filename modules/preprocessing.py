"""
Preprocessing Pipeline for RESTORE AI
Handles image loading, format validation, aspect-preserving dimension normalization,
and paired dataset generation.
"""

import io
from pathlib import Path
from typing import Tuple, List, Optional
import numpy as np
import cv2
from PIL import Image

from config import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    TARGET_IMAGE_SIZE,
    DATASET_ORIGINAL_DIR,
    DATASET_DAMAGED_DIR
)
from modules.damage_generator import ImageDamageGenerator


class ImagePreprocessor:
    """
    Preprocessing utility for user image uploads and offline training datasets.
    """

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    @classmethod
    def load_image_from_bytes(cls, file_bytes: bytes) -> np.ndarray:
        """
        Loads an uploaded file byte stream into an RGB uint8 numpy array.
        Validates format and handles color space correctly.
        """
        try:
            image_pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")
            return np.array(image_pil, dtype=np.uint8)
        except Exception as e:
            raise ValueError(f"Failed to decode image from bytes: {e}")

    @classmethod
    def load_image_from_path(cls, path: str | Path) -> np.ndarray:
        """
        Loads an image from local filesystem into an RGB uint8 numpy array.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Image not found at path: {p}")
        if p.suffix.lower() not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported image extension {p.suffix}. Supported: {cls.SUPPORTED_EXTENSIONS}")
        
        image_pil = Image.open(p).convert("RGB")
        return np.array(image_pil, dtype=np.uint8)

    @staticmethod
    def prepare_for_model(
        image: np.ndarray,
        target_size: Tuple[int, int] = TARGET_IMAGE_SIZE
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Stores original dimensions (orig_h, orig_w) and resizes & normalizes
        image to [0.0, 1.0] float32 for model inference.
        
        Returns:
            Tuple of:
                - model_tensor: Shaped (1, H, W, C)
                - original_dims: (original_height, original_width)
        """
        orig_h, orig_w = image.shape[0], image.shape[1]
        resized = cv2.resize(image, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        tensor = np.expand_dims(normalized, axis=0)
        return tensor, (orig_h, orig_w)

    @staticmethod
    def postprocess_restored(
        restored_tensor: np.ndarray,
        original_dims: Tuple[int, int]
    ) -> np.ndarray:
        """
        Transforms model output (1, H, W, C) back to uint8 [0, 255]
        and resizes it accurately to the original dimensions preserving proportions.
        """
        if restored_tensor.ndim == 4:
            arr = restored_tensor[0]
        else:
            arr = restored_tensor
            
        arr = np.clip(arr, 0.0, 1.0)
        arr_uint8 = (arr * 255.0).astype(np.uint8)
        
        orig_h, orig_w = original_dims
        if (arr_uint8.shape[0], arr_uint8.shape[1]) != (orig_h, orig_w):
            restored_full = cv2.resize(arr_uint8, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        else:
            restored_full = arr_uint8
            
        return restored_full

    @classmethod
    def create_paired_dataset(
        cls,
        clean_dir: Path = DATASET_ORIGINAL_DIR,
        damaged_dir: Path = DATASET_DAMAGED_DIR,
        samples_per_image: int = 4,
        val_split: float = 0.2,
        max_images: Optional[int] = None,
        max_saved_previews: int = 24
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Offline training helper: scans clean images, extracts random 128x128 patches
        (matching patch-based inference scale), synthesizes diverse damages, saves
        representative damaged previews to disk, and splits by source image to prevent leakage.
        """
        image_files = sorted([
            f for f in clean_dir.iterdir()
            if f.is_file() and f.suffix.lower() in cls.SUPPORTED_EXTENSIONS
        ])

        if not image_files:
            raise ValueError(f"No clean images found in {clean_dir}.")

        rng = np.random.default_rng(42)
        shuffled_files = list(image_files)
        rng.shuffle(shuffled_files)

        if max_images is not None and len(shuffled_files) > max_images:
            shuffled_files = shuffled_files[:max_images]

        num_val = max(1, int(len(shuffled_files) * val_split))
        val_files = shuffled_files[:num_val]
        train_files = shuffled_files[num_val:]
        if not train_files:
            train_files = val_files

        damage_types = [
            "Gaussian Noise",
            "Gaussian Blur",
            "Physical Scratches",
            "Dust & Speckles",
            "Combined Damage"
        ]
        saved_preview_count = 0

        def extract_random_patch(img: np.ndarray, patch_size: int) -> np.ndarray:
            h, w = img.shape[:2]
            if h < patch_size or w < patch_size:
                scale = max(patch_size / float(h), patch_size / float(w))
                nh, nw = max(patch_size, int(np.ceil(h * scale))), max(patch_size, int(np.ceil(w * scale)))
                img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_CUBIC)
                h, w = img.shape[:2]
            y = int(rng.integers(0, h - patch_size + 1)) if h > patch_size else 0
            x = int(rng.integers(0, w - patch_size + 1)) if w > patch_size else 0
            patch = img[y:y + patch_size, x:x + patch_size]
            if rng.random() < 0.5:
                patch = np.ascontiguousarray(patch[:, ::-1, :])
            return patch

        def process_subset(files: List[Path], prefix: str):
            nonlocal saved_preview_count
            X_list, y_list = [], []
            # Pad crop slightly before applying blur/noise so boundary padding does not leak into 128x128
            context_size = IMAGE_WIDTH + 32

            for file_path in files:
                try:
                    clean_img = cls.load_image_from_path(file_path)

                    for i in range(samples_per_image):
                        clean_ctx = extract_random_patch(clean_img, context_size)
                        d_type = damage_types[i % len(damage_types)]
                        noise_val = float(rng.uniform(0.08, 0.40))
                        blur_val = float(rng.uniform(0.15, 0.50))
                        scratch_val = float(rng.uniform(0.20, 0.65))
                        intensity_val = float(rng.uniform(0.35, 0.80))

                        # Include ~10% near-clean samples so the model preserves undamaged areas
                        if rng.random() < 0.10:
                            damaged_ctx = ImageDamageGenerator.apply_gaussian_noise(clean_ctx, intensity=0.04)
                        else:
                            damaged_ctx, _ = ImageDamageGenerator.apply_damage(
                                clean_ctx,
                                damage_type=d_type,
                                noise_level=noise_val,
                                blur_intensity=blur_val,
                                scratch_density=scratch_val,
                                master_intensity=intensity_val
                            )

                        margin = (context_size - IMAGE_WIDTH) // 2
                        clean_patch = clean_ctx[margin:margin + IMAGE_HEIGHT, margin:margin + IMAGE_WIDTH]
                        damaged_patch = damaged_ctx[margin:margin + IMAGE_HEIGHT, margin:margin + IMAGE_WIDTH]

                        if saved_preview_count < max_saved_previews:
                            save_name = f"{prefix}_{file_path.stem}_{d_type.replace(' ', '_').lower()}_{i}.png"
                            save_path = damaged_dir / save_name
                            cv2.imwrite(str(save_path), cv2.cvtColor(damaged_patch, cv2.COLOR_RGB2BGR))
                            saved_preview_count += 1

                        X_list.append(damaged_patch.astype(np.float32) / 255.0)
                        y_list.append(clean_patch.astype(np.float32) / 255.0)
                except Exception as e:
                    print(f"Skipping {file_path}: {e}")
                    continue

            if not X_list:
                raise RuntimeError("Failed to generate paired training samples.")

            return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)

        X_train, y_train = process_subset(train_files, "train")
        X_val, y_val = process_subset(val_files, "val")

        return X_train, y_train, X_val, y_val

