"""
Damage Generator Module for RESTORE AI
Simulates realistic image degradations:
- Gaussian Noise
- Gaussian Blur
- Physical Scratches
- Combined Multi-Type Damage
"""

import numpy as np
import cv2
import random
from typing import Tuple, Optional


class ImageDamageGenerator:
    """
    Synthesizes physical and sensor degradations on clean images
    for damage analysis and training convolutional autoencoders.
    """

    @staticmethod
    def apply_gaussian_noise(image: np.ndarray, intensity: float = 0.3) -> np.ndarray:
        """
        Applies additive Gaussian white noise.
        
        Args:
            image: Input uint8 image (H, W, C) in range [0, 255].
            intensity: Float in [0.0, 1.0] representing noise variance level.
            
        Returns:
            Noisy uint8 image in range [0, 255].
        """
        img_float = image.astype(np.float32) / 255.0
        # Standard deviation scaled by intensity (up to sigma=0.5 at 1.0 intensity)
        sigma = max(0.01, intensity * 0.45)
        gauss = np.random.normal(0, sigma, img_float.shape).astype(np.float32)
        noisy = img_float + gauss
        noisy = np.clip(noisy, 0.0, 1.0)
        return (noisy * 255.0).astype(np.uint8)

    @staticmethod
    def apply_gaussian_blur(image: np.ndarray, intensity: float = 0.5) -> np.ndarray:
        """
        Applies Gaussian spatial low-pass blur.
        
        Args:
            image: Input uint8 image (H, W, C).
            intensity: Float in [0.0, 1.0] representing blur severity.
            
        Returns:
            Blurred uint8 image.
        """
        # Map intensity to odd kernel size between 3 and 25
        k_val = int(intensity * 22)
        if k_val % 2 == 0:
            k_val += 1
        k_val = max(3, k_val)
        
        # Sigma dynamically proportional to kernel size
        sigma = max(0.8, intensity * 7.0)
        blurred = cv2.GaussianBlur(image, (k_val, k_val), sigmaX=sigma, sigmaY=sigma)
        return blurred

    @staticmethod
    def apply_scratches(image: np.ndarray, density: float = 0.5, intensity: float = 0.7) -> np.ndarray:
        """
        Generates realistic physical scratch masks (cracks, gouges, emulsion tears).
        
        Args:
            image: Input uint8 image (H, W, C).
            density: Float in [0.0, 1.0] controlling number of scratches.
            intensity: Float in [0.0, 1.0] controlling scratch thickness and visibility.
            
        Returns:
            Scratched uint8 image.
        """
        h, w, c = image.shape
        scratched = image.copy()
        
        # Number of scratches proportional to density and image dimension
        num_scratches = int(max(3, density * 35))
        
        # Scratch overlay mask
        mask = np.zeros((h, w), dtype=np.uint8)
        
        for _ in range(num_scratches):
            # Pick random start point
            x1 = random.randint(0, w - 1)
            y1 = random.randint(0, h - 1)
            
            # Scratch length and angle
            length = random.randint(int(min(h, w) * 0.1), int(min(h, w) * 0.65))
            angle = random.uniform(0, 2 * np.pi)
            
            # Create a jagged or curved scratch path using random segments
            num_segments = random.randint(3, 7)
            pts = [(x1, y1)]
            curr_x, curr_y = x1, y1
            
            for _ in range(num_segments):
                seg_len = length / num_segments
                curr_angle = angle + random.uniform(-0.35, 0.35)
                next_x = int(curr_x + seg_len * np.cos(curr_angle))
                next_y = int(curr_y + seg_len * np.sin(curr_angle))
                
                next_x = np.clip(next_x, 0, w - 1)
                next_y = np.clip(next_y, 0, h - 1)
                pts.append((next_x, next_y))
                curr_x, curr_y = next_x, next_y
            
            thickness = max(1, int(intensity * 5.0 * random.uniform(0.6, 1.4)))
            
            # Draw polyline for jagged scratch
            for i in range(len(pts) - 1):
                cv2.line(mask, pts[i], pts[i + 1], 255, thickness)
                
            # Add occasional branching micro-fissure
            if random.random() < 0.4:
                branch_pt = random.choice(pts)
                b_angle = angle + random.choice([-1.2, 1.2])
                b_len = random.randint(10, 30)
                bx = int(branch_pt[0] + b_len * np.cos(b_angle))
                by = int(branch_pt[1] + b_len * np.sin(b_angle))
                cv2.line(mask, branch_pt, (np.clip(bx, 0, w - 1), np.clip(by, 0, h - 1)), 255, 1)

        # Apply scratch colors: mix of bright white emulsion loss, aged sepia, and dark cracks
        scratch_pixels = mask > 0
        
        # Color tone variations: 70% white/bright silver, 30% deep crack
        color_scratch = np.zeros_like(image)
        for i in range(c):
            tone = random.randint(220, 255) if random.random() > 0.25 else random.randint(15, 60)
            color_scratch[:, :, i] = tone

        alpha = min(1.0, 0.7 + intensity * 0.3)
        for i in range(c):
            channel = scratched[:, :, i].astype(np.float32)
            c_scratch = color_scratch[:, :, i].astype(np.float32)
            channel[scratch_pixels] = (1 - alpha) * channel[scratch_pixels] + alpha * c_scratch[scratch_pixels]
            scratched[:, :, i] = np.clip(channel, 0, 255).astype(np.uint8)

        return scratched

    @staticmethod
    def apply_dust_and_speckles(image: np.ndarray, density: float = 0.6, intensity: float = 0.75) -> np.ndarray:
        """
        Generates realistic vintage photo dust specks, short white emulsion flecks,
        and small flake artifacts with soft edges.
        """
        h, w, c = image.shape
        damaged = image.astype(np.float32)

        # Scale speck count with image area so 128x128 patches and large photos have realistic density
        area_scale = max(1.0, (h * w) / (160.0 * 160.0))
        num_specks = int(max(18, density * 85 * area_scale))

        bright_mask = np.zeros((h, w), dtype=np.float32)
        dark_mask = np.zeros((h, w), dtype=np.float32)

        for _ in range(num_specks):
            cx = random.randint(0, w - 1)
            cy = random.randint(0, h - 1)
            major = random.randint(1, max(2, int(5 * intensity + 2)))
            minor = random.randint(1, max(1, int(2.2 * intensity + 1)))
            angle = random.uniform(0, 180)
            target = bright_mask if random.random() < 0.85 else dark_mask
            cv2.ellipse(target, (cx, cy), (major, minor), angle, 0, 360, 1.0, -1)

        # Slight feathering matches scanned film/print dust flecks
        bright_mask = cv2.GaussianBlur(bright_mask, (3, 3), 0.7)
        dark_mask = cv2.GaussianBlur(dark_mask, (3, 3), 0.7)

        alpha_b = np.clip(bright_mask * (0.55 + 0.45 * intensity), 0.0, 0.95)[..., np.newaxis]
        alpha_d = np.clip(dark_mask * (0.50 + 0.40 * intensity), 0.0, 0.90)[..., np.newaxis]

        white_val = float(random.randint(228, 255))
        dark_val = float(random.randint(15, 50))
        damaged = damaged * (1.0 - alpha_b) + white_val * alpha_b
        damaged = damaged * (1.0 - alpha_d) + dark_val * alpha_d

        return np.clip(damaged, 0, 255).astype(np.uint8)

    @classmethod
    def apply_damage(
        cls,
        image: np.ndarray,
        damage_type: str,
        noise_level: float = 0.3,
        blur_intensity: float = 0.4,
        scratch_density: float = 0.5,
        master_intensity: float = 0.7
    ) -> Tuple[np.ndarray, dict]:
        """
        Dispatcher that applies selected damage type with parameterized intensity.
        
        Returns:
            Tuple of (damaged_image, params_dict)
        """
        img = image.copy()
        applied_params = {
            "damage_type": damage_type,
            "master_intensity": master_intensity,
            "noise_level": noise_level,
            "blur_intensity": blur_intensity,
            "scratch_density": scratch_density,
        }

        # Scale individual parameters with master_intensity
        scaled_noise = np.clip(noise_level * (0.5 + 0.5 * master_intensity), 0.05, 1.0)
        scaled_blur = np.clip(blur_intensity * (0.5 + 0.5 * master_intensity), 0.05, 1.0)
        scaled_scratches = np.clip(scratch_density * (0.5 + 0.5 * master_intensity), 0.05, 1.0)

        if damage_type == "Gaussian Noise":
            result = cls.apply_gaussian_noise(img, intensity=scaled_noise)
        elif damage_type == "Gaussian Blur":
            result = cls.apply_gaussian_blur(img, intensity=scaled_blur)
        elif damage_type == "Physical Scratches":
            s_img = cls.apply_scratches(img, density=scaled_scratches, intensity=master_intensity)
            result = cls.apply_dust_and_speckles(s_img, density=scaled_scratches * 0.5, intensity=master_intensity)
        elif damage_type == "Dust & Speckles":
            result = cls.apply_dust_and_speckles(img, density=scaled_scratches, intensity=master_intensity)
        elif damage_type in ["Combined Damage", "All Damage Types"]:
            # Sequentially apply scratches, dust flecks, blur, then noise for realistic physical degradation
            s_img = cls.apply_scratches(img, density=scaled_scratches * 0.7, intensity=master_intensity * 0.8)
            d_img = cls.apply_dust_and_speckles(s_img, density=scaled_scratches * 0.7, intensity=master_intensity * 0.85)
            b_img = cls.apply_gaussian_blur(d_img, intensity=scaled_blur * 0.5)
            result = cls.apply_gaussian_noise(b_img, intensity=scaled_noise * 0.5)
        else:
            result = img

        return result, applied_params

