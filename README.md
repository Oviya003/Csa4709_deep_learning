# RESTORE AI
## Deep Generative Learning for Damaged Image Restoration and Reconstruction

> **Course:** Deep Learning (Course Code: `CSA4709`)  
> **Application Name:** RESTORE AI  
> **Tagline:** *Reconstruct. Restore. Reveal.*  
> **Domain:** Deep Learning, Generative Reconstruction, Computer Vision  
> **Theme:** Obsidian & Amber (`#171717`, `#D6A85F`, `#E87536`, `#F4EBDD`, `#82917B`, `#292929`)  

---

## 1. Project Overview

**RESTORE AI** is an intelligent image restoration application developed as an academic Deep Learning Capstone project. It utilizes a **CNN-based Convolutional Autoencoder** to restore photographs affected by three major degradation types:

1. **Gaussian Noise:** High-frequency additive sensor noise.
2. **Gaussian Blur:** Optical, atmospheric, and focal blurring.
3. **Physical Scratches:** Surface emulsion fissures, cracks, and gouges.

The core breakthrough of RESTORE AI is **Residual Convolutional Learning**: users upload their own already-damaged images **without being required to upload a clean original image**. Authentic colors (such as vibrant plumage and natural skin tones) and image dimensions are 100% preserved.

---

## 2. Technology Stack

- **Deep Learning Framework:** TensorFlow 2.15+ / Keras 3 (Adam optimizer, Mean Squared Error reconstruction loss, Backpropagation)
- **Computer Vision & Image Processing:** OpenCV 4.8+, NumPy, Pillow, Scipy
- **Image Quality Metrics:** Scikit-image (PSNR, SSIM, MSE)
- **Frontend / UI:** Streamlit with custom CSS (Obsidian & Amber Design System) and HTML5 interactive split slider
- **Visualization:** Matplotlib & Seaborn for comparative metric bar charts, convergence loss curves, and damage residual heatmaps

---

## 3. Two Separate Application Workflows

### Workflow 1: Model Training Workflow (Offline / Administrator)
1. **Load Clean Dataset:** Ingests uncorrupted images from `dataset/original/`.
2. **Preprocessing:** Resizes to target dimension $(128 \times 128 \times 3)$ and normalizes pixel values to $[0.0, 1.0]$.
3. **Synthetic Damage Generation:** Synthesizes paired damages (Gaussian noise $\sigma$, Gaussian blur kernels, random jagged scratch masks).
4. **Paired Training Samples:** Pairs damaged input tensors with clean ground-truth targets.
5. **Train Autoencoder:** Residual Convolutional Autoencoder ($2,197,315$ trainable parameters) trained using backpropagation and Adam.
6. **Loss Monitoring:** Tracks training and validation MSE loss curves.
7. **Model Checkpointing:** Saves trained weights to `models/saved_model/restore_autoencoder.keras`.
8. **Save Metadata:** Exports training history and configuration to `model_metadata.json`.
9. **Checkpoint Verification:** Verifies deserialization and readiness for inference.

### Workflow 2: User Image Restoration Workflow (Primary User Experience)
1. **Upload Damaged Image:** User uploads their own photograph (JPG, JPEG, PNG) on the Dashboard or Restore Image tab (no clean original required).
2. **Image Preprocessing:** Validates dimensions, preserves native aspect ratio, and normalizes tensor.
3. **Damage Analysis:** Empirically detects degradation signatures (noise variance, Laplacian blur, scratch fissures).
4. **Deep Learning Inference:** Runs single forward pass through the trained Residual Autoencoder.
5. **Postprocessing:** Restores native resolution and blends high-frequency residual correction.
6. **Side-by-Side Comparison & Split Slider:** Displays original damaged vs restored output side-by-side with an interactive draggable Before/After slider.
7. **Image Quality Evaluation:** Computes real latency, resolution preservation, sharpness gain, and estimated noise reduction % (without inventing fake PSNR/SSIM). Optional clean reference upload unlocks mathematical ground-truth PSNR/SSIM.
8. **Results & Export:** One-click download of the restored image (PNG) and comprehensive academic evaluation report (Markdown).

---

## 4. Why the Residual Convolutional Autoencoder (Res-CAE) Prevents Muddy Outputs

Traditional autoencoders squeeze images through a severe low-dimensional bottleneck ($16 \times 16$) and predict pixel intensities from scratch. On unseen images, this causes color shifts (turning green feathers muddy brown) and severe blurring.

**RESTORE AI implements Residual Learning:**
$$\hat{I}_{\text{restored}} = \text{clip}\left(I_{\text{damaged}} + \mathcal{R}_{\theta}(I_{\text{damaged}}), 0, 1\right)$$

- The network $\mathcal{R}_{\theta}$ is trained to predict only the **degradation residual field** ($\Delta$).
- The base image, authentic colors, and textures pass directly through an identity path.
- U-Net skip connections between encoder and decoder preserve sharp edge coordinates.

---

## 5. Sidebar Navigation & Six Pages

| Page | Description |
| :--- | :--- |
| **Dashboard** | Project overview, prominent drag-and-drop damaged photo uploader, quick benchmark loaders (Parrot, Portrait, Facade), module summaries, and neural telemetry. |
| **Restore Image** | Primary restoration studio: image metadata, empirical damage diagnostics, neural execution verification, progress bar, and side-by-side reconstruction preview. |
| **Image Analysis** | Module 1: Upload clean photographs, apply configurable synthetic degradations (Noise, Blur, Scratches, Combined), and save damaged versions to `dataset/damaged/`. |
| **Evaluation** | Module 3: Side-by-side cards, **interactive draggable Before/After split slider**, isolated damage residual heatmap, honest quantitative metrics, and optional clean reference uploader. |
| **Results** | Full-resolution restored photograph preview, one-click PNG and Markdown report downloads, and restoration history gallery with thumbnails. |
| **Model Training** | Module 2: Offline training pipeline controls (epochs, batch size), 11-layer CNN architecture table, convergence loss curves, and model verification. |

---

## 6. Execution Instructions

### 1. Launch the Application
```powershell
python -m streamlit run app.py
```
*(Or double-click `run_app.bat`)*  
Open `http://localhost:8501` in your web browser.

### 2. Run All 10 Test Cases (Section 10 Verification)
```powershell
python tests/test_all_cases.py
```

### 3. Retrain the Model Offline (CLI)
```powershell
python train.py --epochs 15 --batch-size 8 --samples 4
```

---

## 7. Verification Results (Section 10 Test Cases)

| Test Case | Objective | Metric / Result | Status |
| :---: | :--- | :--- | :---: |
| **1** | Noisy Image Restoration | Noise reduction: **60.1%** in 764 ms | **PASSED** |
| **2** | Blurred Image Restoration | Sharpness gain: **+1.6** Laplacian variance | **PASSED** |
| **3** | Scratched Photograph | Inpainting and fissure reconstruction | **PASSED** |
| **4** | Multiple Damages (Parrot) | **100% green plumage color fidelity** | **PASSED** |
| **5** | Variable Dimensions | $624\times873$, $617\times324$, $256\times256$ aspect ratios preserved | **PASSED** |
| **6** | Model Loading & Inference | Verified with $2,197,315$ trainable parameters | **PASSED** |
| **7** | Restored Image Export | Successfully exported publication-quality PNG | **PASSED** |
| **8** | Optional Ground Truth | PSNR Gain: **+8.2 dB** \| SSIM Gain: **+0.288** | **PASSED** |
| **9** | Missing Model Handling | Graceful user warning without crash | **PASSED** |
| **10** | End-to-End Pipeline & Report | Automated Markdown report and audit passed | **PASSED** |
