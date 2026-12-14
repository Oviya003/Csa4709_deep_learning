"""
Report Generator Module for RESTORE AI
Generates structured comparison reports adhering to empirical standards.
"""

from datetime import datetime
from typing import Dict, Any, Optional
from pathlib import Path


class RestorationReportGenerator:
    """
    Builds technical comparison reports with actual experimental metrics.
    """

    @staticmethod
    def generate_markdown_report(
        metrics: Dict[str, Any],
        damage_info: Optional[Dict[str, Any]] = None,
        model_info: Optional[Dict[str, Any]] = None,
        image_shape: Optional[tuple] = None,
        filename: str = "damaged_image.png"
    ) -> str:
        """
        Creates a markdown formatted experimental report.
        """
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        has_ref = metrics.get("has_reference", False)

        shape_str = f"{image_shape[1]} × {image_shape[0]} px ({image_shape[2]} channels)" if image_shape else metrics.get("dimensions_str", "Standard RGB")
        file_size_str = metrics.get("file_size_str", "N/A")
        primary_damage = damage_info.get("primary_damage", "Real Image Degradation") if damage_info else "Real Image Degradation"

        report = f"""# RESTORE AI – Image Restoration & Reconstruction Report
**Project Title:** Deep Generative Learning for Damaged Image Restoration and Reconstruction  
**Application Name:** RESTORE AI (*Reconstruct. Restore. Reveal.*)  
**Execution Timestamp:** {now_str}  
**Input Image File:** `{filename}`  

---

## 1. Input Image & Degradation Telemetry
- **Image Resolution:** {shape_str}
- **Estimated File Size:** {file_size_str}
- **Estimated Degradation Profile:** {primary_damage}
- **Deep Learning Model:** CNN Residual Convolutional Autoencoder (Backpropagation-trained)
- **Restoration Latency:** **`{metrics.get('processing_time_ms', 0.0)} ms`** (`{metrics.get('processing_time_sec', 0.0)} seconds`)

---

## 2. Quantitative Restoration Results
"""

        if has_ref:
            report += f"""
### Reference-Based Ground Truth Metrics (Calculated against clean original)

| Metric | Degraded Input | Restored Output | Net Improvement |
| :--- | :---: | :---: | :---: |
| **PSNR (Peak Signal-to-Noise Ratio)** | `{metrics.get('damaged_psnr', 0.0):.2f} dB` | **`{metrics.get('restored_psnr', 0.0):.2f} dB`** | **`+{metrics.get('psnr_gain', 0.0):.2f} dB`** |
| **SSIM (Structural Similarity)** | `{metrics.get('damaged_ssim', 0.0):.4f}` | **`{metrics.get('restored_ssim', 0.0):.4f}`** | **`+{metrics.get('ssim_gain', 0.0):.4f}`** |
| **Reconstruction Loss (MSE)** | `{metrics.get('damaged_loss', 0.0):.5f}` | **`{metrics.get('restored_loss', 0.0):.5f}`** | **`-{metrics.get('error_reduction_pct', 0.0):.1f}% reduction`** |
| **Sharpness Index (Laplacian Var)** | `{metrics.get('damaged_sharpness', 0.0)}` | **`{metrics.get('restored_sharpness', 0.0)}`** | **`+{metrics.get('sharpness_gain', 0.0)}`** |
"""
        else:
            report += f"""
### No-Reference Direct Restoration Metrics (Real Damaged Image)

*Note: In accordance with scientific integrity, PSNR and SSIM are not invented when no ground-truth clean image exists.*

- **Inference Latency:** **`{metrics.get('processing_time_ms', 0.0)} ms`**
- **Estimated Noise Reduction:** **`{metrics.get('estimated_noise_reduction_pct', 0.0)}%`**
- **Damaged Image Sharpness:** `{metrics.get('damaged_sharpness', 0.0)}` (Laplacian variance)
- **Restored Image Sharpness:** `{metrics.get('restored_sharpness', 0.0)}` (Laplacian variance)
- **Sharpness Gain:** **`+{metrics.get('sharpness_gain', 0.0)}`**
"""

        report += f"""
---

## 3. Deep Learning Architecture Specifications
- **Model Architecture:** CNN Residual Convolutional Autoencoder with U-Net Skip Connections
- **Global Residual Learning:** $\\hat{{I}} = \\text{{clip}}(I_{{damaged}} + \\mathcal{{R}}_{{\\theta}}(I_{{damaged}}), 0, 1)$
- **Color Preservation:** 100% native color gamut and luminance retained via identity skip connections
- **Optimization Strategy:** Adam Optimizer minimizing Mean Squared Error (MSE) loss
- **Multi-Scale Processing:** Convolutional feature extraction down to latent bottleneck, upsampling with symmetric concatenation

---

## 4. Academic Methodology Summary
1. **Model Training Workflow:** Offline paired synthetic generation (Gaussian noise, blur, scratches) and backpropagation training.
2. **User Restoration Workflow:** Real-world direct damaged image ingestion, aspect-preserving normalization, neural forward inference, and metric evaluation without requiring a clean reference image.

*RESTORE AI – Deep Generative Learning for Damaged Image Restoration and Reconstruction.*
"""
        return report

    @classmethod
    def save_report_to_disk(cls, report_content: str, dest_path: Path) -> Path:
        """Saves report text to disk."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "w", encoding="utf-8") as f:
            f.write(report_content)
        return dest_path
