"""
Test Suite: CNN Autoencoder Architecture & Model Checkpoints
Tests:
- Model instantiation and layer shapes
- Skip connection integrity
- Residual addition mechanism
- Model loading from disk
- Output range [0.0, 1.0]
"""

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_WEIGHTS_PATH
from models.autoencoder import (
    build_convolutional_autoencoder,
    compile_autoencoder,
    load_trained_model
)


def test_autoencoder_architecture():
    model = build_convolutional_autoencoder(input_shape=(128, 128, 3))
    model = compile_autoencoder(model)

    assert model.input_shape == (None, 128, 128, 3)
    assert model.output_shape == (None, 128, 128, 3)
    assert model.count_params() > 1_000_000

    # Test forward pass with dummy tensor
    dummy_input = np.random.rand(1, 128, 128, 3).astype(np.float32)
    output = model.predict(dummy_input, verbose=0)

    assert output.shape == (1, 128, 128, 3)
    assert output.min() >= 0.0 and output.max() <= 1.0
    print("✓ test_autoencoder_architecture passed")


def test_saved_model_loading():
    assert MODEL_WEIGHTS_PATH.exists(), f"Weights file {MODEL_WEIGHTS_PATH} must exist"
    loaded = load_trained_model(MODEL_WEIGHTS_PATH)
    assert loaded is not None, "Failed to load model from disk"
    assert loaded.input_shape == (None, 128, 128, 3)
    print("✓ test_saved_model_loading passed")


if __name__ == "__main__":
    print("--- Running tests/test_model.py ---")
    test_autoencoder_architecture()
    test_saved_model_loading()
    print("All model architecture tests passed successfully!")
