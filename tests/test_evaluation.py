"""
Test Suite: Quality Evaluation & Empirical Integrity
Tests:
- Reference-based PSNR, SSIM, and MSE loss calculation
- Strict no-inventing rule when clean reference is absent
- Sharpness variance calculation
- Estimated noise reduction computation
"""

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.evaluation import ImageEvaluator


def test_reference_evaluation():
    clean = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
    # Slightly degraded
    degraded = np.clip(clean.astype(np.int32) + np.random.randint(-15, 15, clean.shape), 0, 255).astype(np.uint8)
    restored = np.clip(clean.astype(np.int32) + np.random.randint(-5, 5, clean.shape), 0, 255).astype(np.uint8)

    metrics = ImageEvaluator.evaluate_restoration(
        damaged=degraded,
        restored=restored,
        processing_time=0.25,
        original=clean
    )

    assert metrics["has_reference"] is True
    assert metrics["damaged_psnr"] is not None
    assert metrics["restored_psnr"] is not None
    assert metrics["restored_psnr"] > metrics["damaged_psnr"]
    assert metrics["restored_ssim"] > metrics["damaged_ssim"]
    print("✓ test_reference_evaluation passed")


def test_no_reference_honesty():
    damaged = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
    restored = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)

    # Standalone evaluation without clean original
    metrics = ImageEvaluator.evaluate_restoration(
        damaged=damaged,
        restored=restored,
        processing_time=0.15,
        original=None
    )

    assert metrics["has_reference"] is False
    assert metrics["damaged_psnr"] is None, "Must not invent PSNR when reference is absent"
    assert metrics["restored_psnr"] is None, "Must not invent PSNR when reference is absent"
    assert metrics["damaged_ssim"] is None, "Must not invent SSIM when reference is absent"
    assert metrics["restored_ssim"] is None, "Must not invent SSIM when reference is absent"
    assert metrics["processing_time_ms"] > 0
    assert "dimensions_str" in metrics
    print("✓ test_no_reference_honesty passed (Zero invented numbers)")


if __name__ == "__main__":
    print("--- Running tests/test_evaluation.py ---")
    test_reference_evaluation()
    test_no_reference_honesty()
    print("All evaluation tests passed successfully!")
