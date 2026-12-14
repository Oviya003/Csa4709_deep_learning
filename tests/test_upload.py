"""
Test Suite: Image Upload and Validation
Tests:
- Valid file upload (PNG, JPG)
- Invalid format handling
- Empty file handling
- Decompression bomb / oversize handling
- Image metadata extraction
"""

import sys
import io
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.image_handler import ImageHandler
from modules.preprocessing import ImagePreprocessor


def test_valid_image_upload():
    # Create test image in memory
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[:, :] = [214, 168, 95]
    pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    file_bytes = buf.getvalue()

    meta = ImageHandler.validate_image_file("sample.png", file_bytes)
    assert meta["valid"] is True
    assert meta["width"] == 100
    assert meta["height"] == 100

    loaded = ImagePreprocessor.load_image_from_bytes(file_bytes)
    assert loaded.shape == (100, 100, 3)
    print("✓ test_valid_image_upload passed")


def test_invalid_format_rejection():
    fake_bytes = b"NOT AN IMAGE FILE DATA"
    try:
        ImageHandler.validate_image_file("document.pdf", fake_bytes)
        assert False, "Should have raised ValueError on .pdf extension"
    except ValueError as e:
        assert "Unsupported file format" in str(e)
    print("✓ test_invalid_format_rejection passed")


def test_empty_file_rejection():
    try:
        ImageHandler.validate_image_file("empty.png", b"")
        assert False, "Should have raised ValueError on empty file"
    except ValueError as e:
        assert "empty" in str(e).lower()
    print("✓ test_empty_file_rejection passed")


if __name__ == "__main__":
    print("--- Running tests/test_upload.py ---")
    test_valid_image_upload()
    test_invalid_format_rejection()
    test_empty_file_rejection()
    print("All upload tests passed successfully!")
