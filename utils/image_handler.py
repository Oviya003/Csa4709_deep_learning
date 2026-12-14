"""
Image Handler Utility for RESTORE AI
Provides robust image IO, format validation, unique naming, base64 encoding,
and tiled overlapping patch partitioning for large photographs.
"""

import os
import io
import time
import base64
import uuid
from pathlib import Path
from typing import Tuple, List, Optional, Dict, Any
import numpy as np
import cv2
from PIL import Image

from config import (
    RESTORED_OUTPUTS_DIR,
    OUTPUTS_DIR
)


class ImageHandler:
    """
    Safe image IO, validation, and multi-scale tiling utilities.
    """

    ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    MAX_IMAGE_DIMENSION = 4096  # Protection against extreme decompression bombs

    @classmethod
    def validate_image_file(cls, filename: str, file_bytes: bytes) -> Dict[str, Any]:
        """
        Validates file extension, magic bytes, and dimensions.
        Returns metadata dict or raises ValueError.
        """
        ext = Path(filename).suffix.lower()
        if ext not in cls.ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format '{ext}'. Allowed formats: {', '.join(cls.ALLOWED_EXTENSIONS)}"
            )

        if len(file_bytes) == 0:
            raise ValueError("Uploaded file is empty (0 bytes).")

        try:
            pil_img = Image.open(io.BytesIO(file_bytes))
            pil_img.verify()
        except Exception as e:
            raise ValueError(f"Corrupted or invalid image data: {e}")

        # Reopen to read dimensions (verify closes the image)
        pil_img = Image.open(io.BytesIO(file_bytes))
        w, h = pil_img.size

        if w > cls.MAX_IMAGE_DIMENSION or h > cls.MAX_IMAGE_DIMENSION:
            raise ValueError(
                f"Image dimensions ({w}x{h}) exceed maximum allowed dimension ({cls.MAX_IMAGE_DIMENSION}px)."
            )

        return {
            "valid": True,
            "filename": filename,
            "width": w,
            "height": h,
            "format": pil_img.format,
            "mode": pil_img.mode,
            "size_bytes": len(file_bytes),
            "size_kb": round(len(file_bytes) / 1024.0, 1)
        }

    @staticmethod
    def generate_unique_filename(prefix: str = "restored", original_name: str = "image.png", ext: str = ".png") -> str:
        """
        Generates a collision-resistant unique filename using timestamp and short uuid.
        """
        base_stem = Path(original_name).stem
        # Clean stem of any special chars
        clean_stem = "".join(c for c in base_stem if c.isalnum() or c in ("-", "_"))[:20]
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        rand_token = uuid.uuid4().hex[:6]
        return f"{prefix}_{clean_stem}_{timestamp}_{rand_token}{ext}"

    @staticmethod
    def to_base64_src(img_rgb: np.ndarray, format: str = "PNG") -> str:
        """
        Encodes an RGB uint8 numpy array to a Base64 data URL for inline HTML rendering.
        """
        pil_img = Image.fromarray(img_rgb.astype(np.uint8))
        buf = io.BytesIO()
        pil_img.save(buf, format=format)
        encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/{format.lower()};base64,{encoded}"

    @staticmethod
    def create_thumbnail(img_rgb: np.ndarray, max_dim: int = 160) -> np.ndarray:
        """
        Downscales image proportionally for quick gallery/history thumbnails.
        """
        h, w = img_rgb.shape[:2]
        if max(h, w) <= max_dim:
            return img_rgb
        scale = max_dim / float(max(h, w))
        nw, nh = int(w * scale), int(h * scale)
        return cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)

    @classmethod
    def get_recent_restorations(cls, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Scans outputs/restored/ for recently processed photographs.
        """
        if not RESTORED_OUTPUTS_DIR.exists():
            return []

        files = sorted(
            [f for f in RESTORED_OUTPUTS_DIR.iterdir() if f.is_file() and f.suffix.lower() in cls.ALLOWED_EXTENSIONS],
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )

        recent = []
        for f in files[:limit]:
            try:
                mtime_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))
                recent.append({
                    "path": f,
                    "filename": f.name,
                    "modified": mtime_str,
                    "size_kb": round(f.stat().st_size / 1024.0, 1)
                })
            except Exception:
                continue
        return recent

    @staticmethod
    def extract_overlapping_patches(
        image: np.ndarray,
        patch_size: int = 128,
        overlap: int = 32
    ) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]], Tuple[int, int]]:
        """
        Extracts overlapping patches from an arbitrary-sized image.
        
        Returns:
            - patches: List of (patch_size, patch_size, 3) arrays
            - coordinates: List of (y1, y2, x1, x2) in original image
            - original_shape: (h, w)
        """
        h, w, c = image.shape
        stride = patch_size - overlap
        
        # Calculate padding if image is smaller than patch size
        pad_h = max(0, patch_size - h)
        pad_w = max(0, patch_size - w)
        if pad_h > 0 or pad_w > 0:
            padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        else:
            padded = image.copy()
            
        ph, pw, _ = padded.shape
        
        y_steps = list(range(0, ph - patch_size + 1, stride))
        if y_steps[-1] + patch_size < ph:
            y_steps.append(ph - patch_size)
            
        x_steps = list(range(0, pw - patch_size + 1, stride))
        if x_steps[-1] + patch_size < pw:
            x_steps.append(pw - patch_size)

        patches = []
        coords = []

        for y in y_steps:
            for x in x_steps:
                patch = padded[y:y + patch_size, x:x + patch_size, :]
                patches.append(patch)
                coords.append((y, y + patch_size, x, x + patch_size))

        return patches, coords, (h, w)

    @staticmethod
    def reconstruct_from_patches(
        patches: List[np.ndarray],
        coords: List[Tuple[int, int, int, int]],
        original_shape: Tuple[int, int],
        patch_size: int = 128
    ) -> np.ndarray:
        """
        Blends overlapping reconstructed patches using a 2D Hann window
        to eliminate visible boundary seams.
        """
        orig_h, orig_w = original_shape
        max_y = max(c[1] for c in coords)
        max_x = max(c[3] for c in coords)

        # 2D Hann blending weight window
        hann_1d = np.hanning(patch_size)
        hann_2d = np.outer(hann_1d, hann_1d)
        hann_weight = np.clip(hann_2d, 0.05, 1.0)
        hann_weight_3d = np.repeat(hann_weight[:, :, np.newaxis], 3, axis=2)

        canvas = np.zeros((max_y, max_x, 3), dtype=np.float32)
        weight_sum = np.zeros((max_y, max_x, 3), dtype=np.float32)

        for patch, (y1, y2, x1, x2) in zip(patches, coords):
            p_float = patch.astype(np.float32)
            canvas[y1:y2, x1:x2, :] += p_float * hann_weight_3d
            weight_sum[y1:y2, x1:x2, :] += hann_weight_3d

        # Normalize by weight sum to avoid brightness artifacts
        weight_sum[weight_sum == 0] = 1.0
        reconstructed = canvas / weight_sum
        reconstructed = np.clip(reconstructed, 0.0, 255.0).astype(np.uint8)

        # Crop to exact original dimensions
        return reconstructed[:orig_h, :orig_w, :]

