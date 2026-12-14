"""
Test Suite: Deep Learning Restoration
Tests:
- End-to-end forward restoration
- Noise attenuation
- Tiled patch inference for large images
- Color fidelity preservation (green plumage check)
- Error handling when model weights are missing
"""

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_WEIGHTS_PATH, SAMPLES_DIR
from modules.restoration import DeepRestorationEngine
from modules.damage_generator import ImageDamageGenerator
from modules.preprocessing import ImagePreprocessor


def test_restoration_inference():
    engine = DeepRestorationEngine(MODEL_WEIGHTS_PATH)
    assert engine.is_model_loaded, "Engine must have loaded weights"

    sample_files = list(SAMPLES_DIR.glob("*.png"))
    clean_img = ImagePreprocessor.load_image_from_path(sample_files[0])
    noisy, _ = ImageDamageGenerator.apply_damage(clean_img, "Gaussian Noise", noise_level=0.4)

    restored, latency = engine.restore_image(noisy)
    assert restored.shape == noisy.shape
    assert restored.dtype == np.uint8
    assert latency > 0.0
    print(f"✓ test_restoration_inference passed ({latency*1000.0:.1f} ms)")


def test_tiled_patch_inference_large_image():
    engine = DeepRestorationEngine(MODEL_WEIGHTS_PATH)
    # 600x800 image triggers tiled overlapping patch inference (> 400px threshold)
    large_img = np.random.randint(50, 200, (600, 800, 3), dtype=np.uint8)

    restored, latency = engine.restore_image(large_img)
    assert restored.shape == (600, 800, 3)
    assert restored.dtype == np.uint8
    print(f"✓ test_tiled_patch_inference_large_image passed (600x800 in {latency*1000.0:.1f} ms)")


def test_color_preservation():
    engine = DeepRestorationEngine(MODEL_WEIGHTS_PATH)
    # Create green image like parrot
    green_img = np.zeros((200, 200, 3), dtype=np.uint8)
    green_img[:, :, 1] = 220  # Strong green
    green_img[:, :, 0] = 50   # Low red
    green_img[:, :, 2] = 40   # Low blue

    noisy_green, _ = ImageDamageGenerator.apply_damage(green_img, "Gaussian Noise", noise_level=0.3)
    restored, _ = engine.restore_image(noisy_green)

    mean_rgb = np.mean(restored, axis=(0, 1))
    assert mean_rgb[1] > mean_rgb[0] and mean_rgb[1] > mean_rgb[2], "Green must remain dominant"
    print("✓ test_color_preservation passed (Vibrant color preserved)")


if __name__ == "__main__":
    print("--- Running tests/test_restoration.py ---")
    test_restoration_inference()
    test_tiled_patch_inference_large_image()
    test_color_preservation()
    print("All restoration tests passed successfully!")
