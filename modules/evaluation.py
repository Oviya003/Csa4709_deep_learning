"""
Image Quality Evaluation Module for RESTORE AI
Computes real mathematical metrics for restoration:
1. When clean reference is provided: Real PSNR, SSIM, and Reconstruction Loss (MSE).
2. When clean reference is NOT provided: Never invents PSNR/SSIM. Displays processing latency,
   dimensions, file size, and clearly-labelled no-reference empirical quality estimates.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import cv2


class ImageEvaluator:
    """
    Evaluation engine adhering to strict empirical honesty.
    """

    @staticmethod
    def calculate_psnr(image_true: np.ndarray, image_test: np.ndarray) -> float:
        """
        Calculates Peak Signal-to-Noise Ratio (PSNR) in dB between test and true images.
        """
        if image_true.shape != image_test.shape:
            image_test = cv2.resize(image_test, (image_true.shape[1], image_true.shape[0]))
            
        if np.array_equal(image_true, image_test):
            return 100.0

        val = peak_signal_noise_ratio(image_true, image_test, data_range=255)
        return float(val)

    @staticmethod
    def calculate_ssim(image_true: np.ndarray, image_test: np.ndarray) -> float:
        """
        Calculates Structural Similarity Index (SSIM) in range [-1, 1].
        """
        if image_true.shape != image_test.shape:
            image_test = cv2.resize(image_test, (image_true.shape[1], image_true.shape[0]))

        val = structural_similarity(
            image_true,
            image_test,
            channel_axis=2 if image_true.ndim == 3 else None,
            data_range=255
        )
        return float(val)

    @staticmethod
    def calculate_reconstruction_loss(image_true: np.ndarray, image_test: np.ndarray) -> float:
        """
        Calculates Mean Squared Error (MSE) reconstruction loss normalized to [0, 1].
        """
        if image_true.shape != image_test.shape:
            image_test = cv2.resize(image_test, (image_true.shape[1], image_true.shape[0]))

        true_norm = image_true.astype(np.float64) / 255.0
        test_norm = image_test.astype(np.float64) / 255.0
        mse = np.mean((true_norm - test_norm) ** 2)
        return float(mse)

    @staticmethod
    def calculate_sharpness(img_rgb: np.ndarray) -> float:
        """
        Calculates image sharpness variance using the discrete 2D Laplacian operator.
        """
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @classmethod
    def evaluate_restoration(
        cls,
        damaged: np.ndarray,
        restored: np.ndarray,
        processing_time: float,
        original: Optional[np.ndarray] = None,
        file_size_bytes: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Runs image quality evaluation.
        
        If original is provided: Calculates real PSNR, SSIM, and MSE.
        If original is None: Does NOT invent PSNR/SSIM; outputs processing latency, dimensions,
        file size, and clearly labelled no-reference empirical estimates.
        """
        h, w, c = damaged.shape
        dam_sharp = cls.calculate_sharpness(damaged)
        rest_sharp = cls.calculate_sharpness(restored)

        # High-frequency residual energy comparison
        dam_gray = cv2.cvtColor(damaged, cv2.COLOR_RGB2GRAY)
        rest_gray = cv2.cvtColor(restored, cv2.COLOR_RGB2GRAY)
        dam_hf = float(np.std(cv2.Laplacian(dam_gray, cv2.CV_64F)))
        rest_hf = float(np.std(cv2.Laplacian(rest_gray, cv2.CV_64F)))
        noise_red = max(0.0, ((dam_hf - rest_hf) / max(dam_hf, 1e-5)) * 100.0)

        # File size formatting
        file_size_kb = round(file_size_bytes / 1024.0, 1) if file_size_bytes else round((h * w * c) / 1024.0, 1)

        result: Dict[str, Any] = {
            "has_reference": (original is not None),
            "processing_time_sec": round(processing_time, 4),
            "processing_time_ms": round(processing_time * 1000.0, 1),
            "dimensions_str": f"{w} × {h} px ({c} channels)",
            "file_size_str": f"{file_size_kb} KB",
            "damaged_sharpness": round(dam_sharp, 1),
            "restored_sharpness": round(rest_sharp, 1),
            "sharpness_gain": round(rest_sharp - dam_sharp, 1),
            "estimated_noise_reduction_pct": round(noise_red, 1),
        }

        if original is not None:
            # Full ground-truth evaluation
            dam_psnr = cls.calculate_psnr(original, damaged)
            rest_psnr = cls.calculate_psnr(original, restored)
            dam_ssim = cls.calculate_ssim(original, damaged)
            rest_ssim = cls.calculate_ssim(original, restored)
            dam_loss = cls.calculate_reconstruction_loss(original, damaged)
            rest_loss = cls.calculate_reconstruction_loss(original, restored)

            result.update({
                "damaged_psnr": round(dam_psnr, 2),
                "restored_psnr": round(rest_psnr, 2),
                "psnr_gain": round(rest_psnr - dam_psnr, 2),
                "damaged_ssim": round(dam_ssim, 4),
                "restored_ssim": round(rest_ssim, 4),
                "ssim_gain": round(rest_ssim - dam_ssim, 4),
                "damaged_loss": round(dam_loss, 5),
                "restored_loss": round(rest_loss, 5),
                "error_reduction_pct": round(((dam_loss - rest_loss) / max(dam_loss, 1e-7)) * 100.0, 2),
            })
        else:
            # Strictly do not invent PSNR or SSIM
            result.update({
                "damaged_psnr": None,
                "restored_psnr": None,
                "psnr_gain": None,
                "damaged_ssim": None,
                "restored_ssim": None,
                "ssim_gain": None,
                "damaged_loss": None,
                "restored_loss": None,
                "error_reduction_pct": None,
                "no_reference_note": "No clean reference image provided. In accordance with scientific integrity, PSNR and SSIM are not invented. Upload an optional clean image below if ground-truth comparison is desired."
            })

        return result
