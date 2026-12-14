"""
Damage Analysis Module for RESTORE AI
Analyses uploaded images and estimates degradation characteristics:
- Gaussian / Sensor Noise
- Optical / Focal Blur
- Physical Surface Scratches & Cracks
- Multiple Degradation Types

All outputs are clearly labelled as empirical scientific estimates.
"""

from typing import Dict, Any, Tuple
import numpy as np
import cv2


class ImageDamageAnalyzer:
    """
    Empirical degradation estimator using signal processing and morphological features.
    """

    @staticmethod
    def estimate_noise(img_rgb: np.ndarray) -> Dict[str, Any]:
        """
        Estimates additive sensor/Gaussian noise variance using high-frequency residual filtering.
        """
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        # Apply high-pass filter: Difference between original and median smoothed
        smoothed = cv2.medianBlur(gray, 3)
        hf_diff = cv2.absdiff(gray, smoothed)
        noise_sigma = float(np.std(hf_diff))

        # Severity mapping
        if noise_sigma > 12.0:
            severity = "Heavy Noise"
            presence = True
            confidence = "High (Estimated)"
        elif noise_sigma > 5.5:
            severity = "Moderate Noise"
            presence = True
            confidence = "Medium (Estimated)"
        elif noise_sigma > 2.5:
            severity = "Mild Noise"
            presence = True
            confidence = "Low (Estimated)"
        else:
            severity = "Minimal / Clean"
            presence = False
            confidence = "Negligible"

        return {
            "presence": presence,
            "severity": severity,
            "noise_sigma": round(noise_sigma, 2),
            "confidence": confidence,
            "description": f"Estimated noise variance level σ ≈ {noise_sigma:.2f}. " + 
                           ("High-frequency grain and sensor noise detected." if presence else "No significant noise detected.")
        }

    @staticmethod
    def estimate_blur(img_rgb: np.ndarray) -> Dict[str, Any]:
        """
        Estimates optical/motion blur severity via Laplacian variance.
        Low variance indicates attenuation of high-frequency edges.
        """
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if lap_var < 100.0:
            severity = "Severe Blur"
            presence = True
            confidence = "High (Estimated)"
        elif lap_var < 280.0:
            severity = "Moderate Blur"
            presence = True
            confidence = "Medium (Estimated)"
        elif lap_var < 480.0:
            severity = "Mild Blur"
            presence = True
            confidence = "Low (Estimated)"
        else:
            severity = "Sharp / Crisp Edges"
            presence = False
            confidence = "High Edge Energy"

        return {
            "presence": presence,
            "severity": severity,
            "laplacian_variance": round(lap_var, 1),
            "confidence": confidence,
            "description": f"Laplacian edge variance is {lap_var:.1f}. " +
                           ("Significant attenuation of edge gradients indicates optical blur." if presence else "Edge gradients are sharply defined.")
        }

    @staticmethod
    def estimate_scratches(img_rgb: np.ndarray) -> Dict[str, Any]:
        """
        Estimates physical surface scratches, emulsion gouges, and fissures
        via directional morphological top-hat and black-hat operators.
        """
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        
        # Test vertical and horizontal linear structural elements
        k_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11))
        k_horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1))

        th_v = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_vert)
        th_h = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_horiz)
        bh_v = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_vert)
        bh_h = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_horiz)

        scratch_resp = cv2.add(cv2.add(th_v, th_h), cv2.add(bh_v, bh_h))
        _, scratch_mask = cv2.threshold(scratch_resp, 30, 255, cv2.THRESH_BINARY)
        
        num_pixels = int(np.count_nonzero(scratch_mask))
        scratch_ratio = float(num_pixels) / float(gray.size)

        if scratch_ratio > 0.015:
            severity = "Dense Scratches / Fissures"
            presence = True
            confidence = "High (Estimated)"
        elif scratch_ratio > 0.004:
            severity = "Moderate Scratches"
            presence = True
            confidence = "Medium (Estimated)"
        elif scratch_ratio > 0.001:
            severity = "Minor Scratches / Dust"
            presence = True
            confidence = "Low (Estimated)"
        else:
            severity = "No Scratches Detected"
            presence = False
            confidence = "Negligible"

        return {
            "presence": presence,
            "severity": severity,
            "scratch_density_pct": round(scratch_ratio * 100.0, 3),
            "scratch_pixels_estimated": num_pixels,
            "confidence": confidence,
            "description": f"Scratch structural mask density: {scratch_ratio*100.0:.2f}%. " +
                           ("Anomalous linear fissures detected on surface." if presence else "Surface shows no prominent scratch artifacts.")
        }

    @classmethod
    def analyze_image(cls, img_rgb: np.ndarray) -> Dict[str, Any]:
        """
        Performs holistic degradation analysis across noise, blur, and scratches.
        
        Returns:
            Dictionary containing individual metrics and estimated primary degradation type.
        """
        noise_info = cls.estimate_noise(img_rgb)
        blur_info = cls.estimate_blur(img_rgb)
        scratch_info = cls.estimate_scratches(img_rgb)

        detected_types = []
        if noise_info["presence"]:
            detected_types.append("Gaussian Noise")
        if blur_info["presence"]:
            detected_types.append("Gaussian Blur")
        if scratch_info["presence"]:
            detected_types.append("Physical Scratches")

        if len(detected_types) > 1:
            primary_damage = "Multiple Degradation Types (" + " + ".join(detected_types) + ")"
        elif len(detected_types) == 1:
            primary_damage = detected_types[0]
        else:
            primary_damage = "Mixed / Mild Degradation"

        return {
            "is_estimate": True,
            "primary_damage": primary_damage,
            "detected_count": len(detected_types),
            "noise": noise_info,
            "blur": blur_info,
            "scratches": scratch_info,
            "summary_note": "Damage classification is empirically estimated using high-frequency edge energy, residual variance, and directional morphological filters."
        }

