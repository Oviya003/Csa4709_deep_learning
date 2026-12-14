"""
Test Suite: Preprocessing & Aspect-Ratio Preservation
Tests:
- RGB conversion
- Normalization to [0.0, 1.0]
- Storing original dimensions
- Preserving aspect ratio on postprocessing
- Handling different resolutions
"""

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.preprocessing import ImagePreprocessor


def test_normalization_and_dimensions():
    # Test with rectangular aspect ratio (320x480)
    img = np.random.randint(0, 256, (320, 480, 3), dtype=np.uint8)
    tensor, orig_dims = ImagePreprocessor.prepare_for_model(img, target_size=(128, 128))

    assert tensor.shape == (1, 128, 128, 3)
    assert tensor.dtype == np.float32
    assert tensor.min() >= 0.0 and tensor.max() <= 1.0
    assert orig_dims == (320, 480)
    print("✓ test_normalization_and_dimensions passed")


def test_postprocess_aspect_recovery():
    img = np.random.randint(0, 256, (624, 873, 3), dtype=np.uint8)
    tensor, orig_dims = ImagePreprocessor.prepare_for_model(img, target_size=(128, 128))

    # Mock restored tensor (1, 128, 128, 3)
    restored_tensor = np.copy(tensor)
    reconstructed = ImagePreprocessor.postprocess_restored(restored_tensor, orig_dims)

    assert reconstructed.shape == (624, 873, 3)
    assert reconstructed.dtype == np.uint8
    print("✓ test_postprocess_aspect_recovery passed")


if __name__ == "__main__":
    print("--- Running tests/test_preprocessing.py ---")
    test_normalization_and_dimensions()
    test_postprocess_aspect_recovery()
    print("All preprocessing tests passed successfully!")
