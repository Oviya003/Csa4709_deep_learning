"""
Comprehensive Smoke Test for RESTORE AI
Tests all modules, model inference, and metric calculations end-to-end.
"""

import sys
from pathlib import Path
import time
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    MODEL_WEIGHTS_PATH,
    MODEL_HISTORY_PATH,
    DATASET_ORIGINAL_DIR,
    SAMPLES_DIR
)
from modules.damage_generator import ImageDamageGenerator
from modules.image_preprocessing import ImagePreprocessor
from modules.restoration import DeepRestorationEngine
from modules.evaluation import ImageEvaluator
from utils.visualization import (
    plot_psnr_comparison,
    plot_ssim_comparison,
    plot_combined_metric_comparison,
    plot_training_history,
    plot_triptych
)
from utils.report_generator import RestorationReportGenerator


def run_smoke_test():
    print("=" * 60)
    print("  RUNNING COMPREHENSIVE SMOKE TEST FOR RESTORE AI")
    print("=" * 60)

    # 1. Check Model Weights
    print("\n[1/6] Verifying Saved Model Weights & History...")
    assert MODEL_WEIGHTS_PATH.exists(), f"Weights file missing: {MODEL_WEIGHTS_PATH}"
    assert MODEL_HISTORY_PATH.exists(), f"History file missing: {MODEL_HISTORY_PATH}"
    print(f"  ✓ Model weights verified at: {MODEL_WEIGHTS_PATH}")

    # 2. Check Samples
    print("\n[2/6] Verifying Benchmark Samples...")
    sample_files = list(SAMPLES_DIR.glob("*.png"))
    assert len(sample_files) >= 5, f"Expected 5 sample images, found {len(sample_files)}"
    print(f"  ✓ Found {len(sample_files)} benchmark images")

    # 3. Test Damage Generator
    print("\n[3/6] Testing Module 1: Image Damage Generator...")
    clean_img = ImagePreprocessor.load_image_from_path(sample_files[0])
    orig_shape = clean_img.shape
    print(f"  Loaded test image: shape={orig_shape}")

    damage_types = ["Gaussian Noise", "Gaussian Blur", "Physical Scratches", "Combined Damage"]
    for dtype in damage_types:
        d_img, p = ImageDamageGenerator.apply_damage(clean_img, damage_type=dtype, master_intensity=0.7)
        assert d_img.shape == orig_shape, f"Shape mismatch for {dtype}: {d_img.shape} vs {orig_shape}"
        assert not np.array_equal(clean_img, d_img), f"Damage generator produced identical image for {dtype}"
        print(f"  ✓ {dtype} generated successfully (shape: {d_img.shape})")

    # 4. Test Model Loading and Inference
    print("\n[4/6] Testing Module 2: Deep Learning Restoration...")
    engine = DeepRestorationEngine(MODEL_WEIGHTS_PATH)
    assert engine.is_model_loaded, "Engine failed to load model"
    summary = engine.get_model_summary()
    print(f"  ✓ Engine loaded successfully. Trainable params: {summary['trainable_parameters']:,}")

    # Run inference on noisy image
    noisy_img, _ = ImageDamageGenerator.apply_damage(clean_img, "Gaussian Noise", noise_level=0.35, master_intensity=0.7)
    restored_img, proc_time = engine.restore_image(noisy_img)
    assert restored_img.shape == orig_shape, f"Restored shape mismatch: {restored_img.shape} vs {orig_shape}"
    assert restored_img.dtype == np.uint8, f"Restored dtype mismatch: {restored_img.dtype}"
    print(f"  ✓ Inference completed in {proc_time*1000.0:.1f} ms. Output shape: {restored_img.shape}")

    # 5. Test Quality Evaluation
    print("\n[5/6] Testing Module 3: Image Quality Evaluation...")
    metrics = ImageEvaluator.evaluate_full_restoration(clean_img, noisy_img, restored_img, proc_time)
    print(f"  ✓ PSNR: Damaged={metrics['damaged_psnr']} dB | Restored={metrics['restored_psnr']} dB (Gain: +{metrics['psnr_gain']} dB)")
    print(f"  ✓ SSIM: Damaged={metrics['damaged_ssim']} | Restored={metrics['restored_ssim']} (Gain: +{metrics['ssim_gain']})")
    print(f"  ✓ Loss: Damaged={metrics['damaged_loss']} | Restored={metrics['restored_loss']} (Reduction: {metrics['error_reduction_pct']}%)")
    assert isinstance(metrics['damaged_psnr'], float)
    assert isinstance(metrics['restored_ssim'], float)

    # 6. Test Visualizations & Reports
    print("\n[6/6] Testing Visualizations & Report Generator...")
    fig1 = plot_psnr_comparison(metrics['damaged_psnr'], metrics['restored_psnr'])
    fig2 = plot_ssim_comparison(metrics['damaged_ssim'], metrics['restored_ssim'])
    fig3 = plot_training_history(engine.history)
    fig4 = plot_triptych(clean_img, noisy_img, restored_img)
    assert fig1 is not None and fig2 is not None and fig3 is not None and fig4 is not None
    print("  ✓ All Matplotlib charts rendered successfully")

    report_md = RestorationReportGenerator.generate_markdown_report(
        metrics=metrics,
        damage_info={"damage_type": "Gaussian Noise", "master_intensity": 0.7},
        model_info=summary,
        image_shape=clean_img.shape
    )
    assert "RESTORE AI" in report_md
    assert str(metrics['restored_psnr']) in report_md
    print("  ✓ Markdown technical comparison report generated successfully")

    print("\n" + "=" * 60)
    print("  ALL SMOKE TESTS PASSED! RESTORE AI IS 100% FUNCTIONAL!")
    print("=" * 60)


if __name__ == "__main__":
    run_smoke_test()

