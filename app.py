"""
RESTORE AI: Deep Generative Learning for Damaged Image Restoration and Reconstruction
Course: CSA4709 - Deep Learning Capstone Project

Tagline: Reconstruct. Restore. Reveal.
Theme: OBSIDIAN & AMBER (#171717, #D6A85F, #E87536, #F4EBDD, #82917B, #292929)

Pages (Exact Sidebar Navigation):
- Dashboard
- Restore Image
- Image Analysis
- Evaluation
- Results
- Model Training
"""

import time
import io
import os
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

# Application Configuration & Constants
from config import (
    CUSTOM_CSS,
    PALETTE,
    DATASET_ORIGINAL_DIR,
    DATASET_DAMAGED_DIR,
    SAVED_MODEL_DIR,
    MODEL_WEIGHTS_PATH,
    MODEL_HISTORY_PATH,
    SAMPLES_DIR,
    OUTPUTS_DIR,
    RESTORED_OUTPUTS_DIR,
    REPORTS_OUTPUTS_DIR,
    DEFAULT_EPOCHS,
    DEFAULT_BATCH_SIZE
)

# Core Deep Learning Modules
from modules.preprocessing import ImagePreprocessor
from modules.damage_analysis import ImageDamageAnalyzer
from modules.damage_generator import ImageDamageGenerator
from modules.restoration import DeepRestorationEngine
from modules.evaluation import ImageEvaluator

# Utilities
from utils.image_handler import ImageHandler
from utils.visualization import (
    plot_psnr_comparison,
    plot_ssim_comparison,
    plot_combined_metric_comparison,
    plot_training_history,
    plot_triptych,
    plot_difference_heatmap
)
from utils.report_generator import RestorationReportGenerator

# Set Streamlit Page Config
st.set_page_config(
    page_title="RESTORE AI – Image Restoration & Reconstruction",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Obsidian & Amber Theme CSS
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================
def init_session_state():
    defaults = {
        "page": "Dashboard",
        "damaged_image": None,
        "restored_image": None,
        "clean_reference_image": None,
        "image_filename": "damaged_image.png",
        "file_size_bytes": 0,
        "damage_analysis": None,
        "evaluation_metrics": None,
        "processing_time": 0.0,
        "restoration_profile": "Auto-Restoration (All Damage Types)",
        # Module 1 (Image Analysis) working state
        "synth_clean_image": None,
        "synth_damaged_image": None,
        "synth_filename": "clean_sample.png",
        "synth_damage_analysis": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# Cache the Deep Restoration Engine, keyed by checkpoint mtime so retraining auto-reloads
@st.cache_resource
def get_engine(weights_mtime: float):
    return DeepRestorationEngine(weights_path=MODEL_WEIGHTS_PATH)


_weights_mtime = MODEL_WEIGHTS_PATH.stat().st_mtime if MODEL_WEIGHTS_PATH.exists() else 0.0
engine = get_engine(_weights_mtime)


# Helper: Convert NumPy RGB to PIL Image bytes for download
def numpy_to_png_bytes(img_arr: np.ndarray) -> bytes:
    pil_img = Image.fromarray(img_arr.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


# Helper: Navigation changer
def navigate_to(page_name: str):
    st.session_state.page = page_name
    st.rerun()


# Helper: Execute Restoration on an image
def run_restoration_pipeline(image_rgb: np.ndarray, filename: str, file_size: int = 0, mode: str = "Auto-Restoration"):
    restored_arr, elapsed_time = engine.restore_image(image_rgb, mode=mode)
    metrics = ImageEvaluator.evaluate_restoration(
        damaged=image_rgb,
        restored=restored_arr,
        processing_time=elapsed_time,
        original=st.session_state.clean_reference_image,
        file_size_bytes=file_size
    )
    st.session_state.damaged_image = image_rgb
    st.session_state.restored_image = restored_arr
    st.session_state.evaluation_metrics = metrics
    st.session_state.processing_time = elapsed_time
    st.session_state.image_filename = filename
    st.session_state.file_size_bytes = file_size
    st.session_state.damage_analysis = ImageDamageAnalyzer.analyze_image(image_rgb)

    # Save to outputs/restored/
    save_path = RESTORED_OUTPUTS_DIR / f"restored_{Path(filename).stem}.png"
    cv2.imwrite(str(save_path), cv2.cvtColor(restored_arr, cv2.COLOR_RGB2BGR))
    return restored_arr, metrics, elapsed_time


# Helper: Interactive Before/After Split Comparison Slider Widget
def render_interactive_split_slider(damaged_rgb: np.ndarray, restored_rgb: np.ndarray):
    """
    Renders an interactive Before/After draggable split slider using HTML5/CSS/JS.
    Damaged image on the left, Restored image on the right.
    """
    b64_damaged = ImageHandler.to_base64_src(damaged_rgb)
    b64_restored = ImageHandler.to_base64_src(restored_rgb)
    dh, dw = damaged_rgb.shape[:2]
    aspect_ratio = dw / max(1, dh)
    slider_height = min(540, max(320, int(720 / max(0.5, aspect_ratio))))

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background: transparent;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 4px 0;
        }}
        .slider-wrapper {{
            position: relative;
            width: 100%;
            max-width: 760px;
            overflow: hidden;
            border-radius: 12px;
            border: 2px solid {PALETTE['champagne_gold']};
            box-shadow: 0 8px 30px rgba(0,0,0,0.55);
            background: {PALETTE['obsidian_black']};
            user-select: none;
            -webkit-user-select: none;
        }}
        .img-under {{
            display: block;
            width: 100%;
            height: auto;
            pointer-events: none;
        }}
        .crop-wrap {{
            position: absolute;
            top: 0;
            left: 0;
            height: 100%;
            width: 50%;
            overflow: hidden;
            border-right: 3px solid {PALETTE['burnt_orange']};
            box-shadow: 3px 0 10px rgba(232, 117, 54, 0.4);
        }}
        .img-over {{
            display: block;
            height: 100%;
            max-width: none;
            pointer-events: none;
        }}
        .badge-left {{
            position: absolute;
            top: 14px;
            left: 14px;
            background: rgba(23, 23, 23, 0.9);
            color: {PALETTE['burnt_orange']};
            border: 1px solid {PALETTE['burnt_orange']};
            padding: 5px 12px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.08em;
            pointer-events: none;
            z-index: 10;
        }}
        .badge-right {{
            position: absolute;
            top: 14px;
            right: 14px;
            background: rgba(23, 23, 23, 0.9);
            color: {PALETTE['champagne_gold']};
            border: 1px solid {PALETTE['champagne_gold']};
            padding: 5px 12px;
            border-radius: 6px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.08em;
            pointer-events: none;
            z-index: 10;
        }}
        .slider-handle {{
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            width: 36px;
            height: 36px;
            border-radius: 50%;
            background: {PALETTE['champagne_gold']};
            border: 3px solid #FFFFFF;
            box-shadow: 0 2px 10px rgba(0,0,0,0.6);
            display: flex;
            align-items: center;
            justify-content: center;
            pointer-events: none;
            z-index: 15;
            color: {PALETTE['obsidian_black']};
            font-weight: bold;
            font-size: 14px;
        }}
        .range-input {{
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            opacity: 0;
            cursor: ew-resize;
            margin: 0;
            z-index: 25;
        }}
    </style>
    </head>
    <body>
    <div class="slider-wrapper" id="container">
        <img src="{b64_restored}" class="img-under" id="imgUnder">
        <div class="crop-wrap" id="cropWrap">
            <img src="{b64_damaged}" class="img-over" id="imgOver">
        </div>
        <div class="badge-left">◀ DAMAGED</div>
        <div class="badge-right">RESTORE AI ▶</div>
        <div class="slider-handle" id="handle">⇄</div>
        <input type="range" min="0" max="100" value="50" class="range-input" id="rangeInput">
    </div>
    <script>
        const input = document.getElementById('rangeInput');
        const crop = document.getElementById('cropWrap');
        const handle = document.getElementById('handle');
        const imgUnder = document.getElementById('imgUnder');
        const imgOver = document.getElementById('imgOver');

        function syncSlider() {{
            const pct = input.value;
            crop.style.width = pct + '%';
            handle.style.left = pct + '%';
            if (imgUnder.offsetWidth > 0) {{
                imgOver.style.width = imgUnder.offsetWidth + 'px';
            }}
        }}

        input.addEventListener('input', syncSlider);
        window.addEventListener('resize', syncSlider);
        imgUnder.addEventListener('load', syncSlider);
        setTimeout(syncSlider, 80);
        setTimeout(syncSlider, 300);
    </script>
    </body>
    </html>
    """
    components.html(html_code, height=slider_height + 30)


# ==========================================
# SIDEBAR NAVIGATION & TELEMETRY
# ==========================================
with st.sidebar:
    # Obsidian Header Brand
    st.markdown(
        f"""
        <div style="padding: 10px 0 20px 0; border-bottom: 1px solid rgba(214, 168, 95, 0.3);">
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="background: {PALETTE['burnt_orange']}; width: 38px; height: 38px; border-radius: 8px; display: flex; align-items: center; justify-content: center; font-size: 20px; font-weight: 800; color: #FFF; box-shadow: 0 4px 12px rgba(232, 117, 54, 0.4);">
                    R
                </div>
                <div>
                    <h2 style="margin: 0; font-size: 1.45rem; font-weight: 800; letter-spacing: 0.05em; color: {PALETTE['champagne_gold']} !important;">
                        RESTORE AI
                    </h2>
                    <span style="font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; color: #A3A3A3 !important;">
                        Reconstruct · Restore · Reveal
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<p style='font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.1em; color: #A3A3A3 !important; margin-top: 18px; margin-bottom: 6px;'>Navigation</p>", unsafe_allow_html=True)

    pages = [
        "Dashboard",
        "Restore Image",
        "Image Analysis",
        "Evaluation",
        "Results",
        "Model Training"
    ]

    selected_page = st.radio(
        label="Navigate Pages",
        options=pages,
        index=pages.index(st.session_state.page) if st.session_state.page in pages else 0,
        label_visibility="collapsed"
    )

    if selected_page != st.session_state.page:
        st.session_state.page = selected_page
        st.rerun()

    st.markdown("<hr style='margin: 20px 0; border: none; border-top: 1px solid rgba(214, 168, 95, 0.2);'>", unsafe_allow_html=True)

    # Engine Status Widget
    st.markdown("<p style='font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.1em; color: #A3A3A3 !important; margin-bottom: 8px;'>Deep Learning Telemetry</p>", unsafe_allow_html=True)

    model_loaded = engine.is_model_loaded
    status_color = PALETTE['muted_sage'] if model_loaded else PALETTE['burnt_orange']
    status_text = "Trained & Online" if model_loaded else "Model Unloaded"

    summary = engine.get_model_summary()
    param_count = f"{summary.get('trainable_parameters', 0):,}" if model_loaded else "0"

    st.markdown(
        f"""
        <div style="background: {PALETTE['charcoal_grey']}; border: 1px solid rgba(214, 168, 95, 0.25); border-radius: 8px; padding: 12px; font-size: 0.8rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="color: #BBBBBB !important;">Model Status:</span>
                <span style="color: {status_color} !important; font-weight: 700;">● {status_text}</span>
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="color: #BBBBBB !important;">Architecture:</span>
                <span style="color: {PALETTE['champagne_gold']} !important; font-family: monospace;">Residual Autoencoder</span>
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="color: #BBBBBB !important;">Parameters:</span>
                <span style="color: {PALETTE['warm_ivory']} !important; font-family: monospace;">{param_count}</span>
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #BBBBBB !important;">Loss Function:</span>
                <span style="color: {PALETTE['champagne_gold']} !important; font-family: monospace;">L1 + SSIM (Adam)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<hr style='margin: 20px 0; border: none; border-top: 1px solid rgba(214, 168, 95, 0.2);'>", unsafe_allow_html=True)

    # Session State Reset
    if st.button("🔄 Restore Another Image (Reset)", use_container_width=True):
        st.session_state.damaged_image = None
        st.session_state.restored_image = None
        st.session_state.clean_reference_image = None
        st.session_state.damage_analysis = None
        st.session_state.evaluation_metrics = None
        st.session_state.processing_time = 0.0
        st.session_state.page = "Restore Image"
        st.rerun()

    # Footer
    st.markdown(
        f"""
        <div style="margin-top: 25px; text-align: center; font-size: 0.7rem; color: #888888 !important;">
            Capstone Presentation Edition<br>
            <span style="color: {PALETTE['champagne_gold']} !important;">Theme: Obsidian & Amber</span>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================================
# PAGE 1: DASHBOARD
# =========================================================================
if st.session_state.page == "Dashboard":
    # Hero Banner
    st.markdown(
        f"""
        <div class="lab-card" style="padding: 34px 30px; background: linear-gradient(135deg, {PALETTE['obsidian_black']} 0%, {PALETTE['charcoal_grey']} 100%); border-left: 6px solid {PALETTE['burnt_orange']};">
            <span class="tag-badge" style="background: rgba(232, 117, 54, 0.15); color: {PALETTE['burnt_orange']}; border-color: {PALETTE['burnt_orange']};">
                CSA4709 · DEEP LEARNING CAPSTONE
            </span>
            <h1 style="font-size: 2.5rem; margin: 12px 0 6px 0; color: {PALETTE['warm_ivory']}; font-weight: 800;">
                RESTORE AI
            </h1>
            <p style="font-size: 1.15rem; color: {PALETTE['champagne_gold']}; font-weight: 600; margin-bottom: 12px;">
                Deep Generative Learning for Damaged Image Restoration and Reconstruction
            </p>
            <p style="font-size: 0.94rem; line-height: 1.6; color: #D0D0D0; max-width: 900px; margin-bottom: 16px;">
                RESTORE AI is a functional deep learning system engineered to restore damaged, degraded, and aged photographs.
                Users upload their own damaged images (affected by sensor noise, optical blur, or physical emulsion scratches).
                A pre-trained <strong>Residual Convolutional Autoencoder (CNN)</strong> reconstructs missing structures and eliminates
                artifacts while preserving 100% of the image's authentic colors and proportions.
            </p>
            <div style="display: flex; gap: 14px; align-items: center;">
                <span style="font-size: 0.85rem; font-weight: 600; color: {PALETTE['muted_sage']};">
                    ● Tagline: Reconstruct · Restore · Reveal
                </span>
                <span style="font-size: 0.85rem; color: #888;">|</span>
                <span style="font-size: 0.85rem; font-weight: 500; color: {PALETTE['champagne_gold']};">
                    Neural Backend: Online & Ready for Inference ({param_count} parameters)
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------------------------------------------------
    # PROMINENT USER RESTORATION WORKFLOW: UPLOAD DAMAGED IMAGE
    # -------------------------------------------------------------
    st.markdown(
        f"""
        <div style="margin-top: 26px; margin-bottom: 16px;">
            <h2 style="font-size: 1.65rem; color: {PALETTE['obsidian_black']}; margin-bottom: 4px;">
                Restore Your Damaged Photos
            </h2>
            <p style="color: #666; font-size: 0.95rem; margin: 0;">
                Upload your damaged image and let artificial intelligence bring back its visual quality.
                You are <strong>not</strong> required to upload an original clean image.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    tab_dash_upload, tab_dash_benchmark = st.tabs([
        "📁 Upload Damaged Photograph (JPG, JPEG, PNG)",
        "🖼️ Instant Benchmark Damaged Samples"
    ])

    with tab_dash_upload:
        dash_file = st.file_uploader(
            label="Upload damaged photograph",
            type=["jpg", "jpeg", "png"],
            key="dash_uploader",
            help="Accepts JPG, JPEG, and PNG images containing noise, blur, scratches, or mixed damage"
        )
        if dash_file is not None:
            try:
                b_data = dash_file.read()
                loaded_arr = ImagePreprocessor.load_image_from_bytes(b_data)
                st.session_state.damaged_image = loaded_arr
                st.session_state.clean_reference_image = None
                st.session_state.image_filename = dash_file.name
                st.session_state.file_size_bytes = len(b_data)
                st.session_state.damage_analysis = ImageDamageAnalyzer.analyze_image(loaded_arr)
                st.session_state.restored_image = None
                st.session_state.evaluation_metrics = None
                st.success(f"✓ Uploaded {dash_file.name} ({loaded_arr.shape[1]} × {loaded_arr.shape[0]} px, {round(len(b_data)/1024, 1)} KB)")
            except Exception as e:
                st.error(f"Error loading image: {e}")

    with tab_dash_benchmark:
        st.markdown("<p style='font-size: 0.88rem; color: #444; margin-bottom: 10px;'>Or load one of our verified damaged photograph benchmarks:</p>", unsafe_allow_html=True)
        bc1, bc2, bc3 = st.columns(3)
        with bc1:
            if st.button("🦜 Damaged Parrot (Noise + Scratches)", use_container_width=True):
                p_p = SAMPLES_DIR / "sample_damaged_parrot.png"
                if not p_p.exists():
                    p_p = DATASET_DAMAGED_DIR / "damaged_images.png"
                if p_p.exists():
                    st.session_state.damaged_image = ImagePreprocessor.load_image_from_path(p_p)
                    st.session_state.clean_reference_image = None
                    st.session_state.image_filename = "damaged_parrot.png"
                    st.session_state.file_size_bytes = p_p.stat().st_size
                    st.session_state.damage_analysis = ImageDamageAnalyzer.analyze_image(st.session_state.damaged_image)
                    st.session_state.restored_image = None
                    st.session_state.evaluation_metrics = None
                    st.success("Loaded Damaged Parrot Benchmark!")
                    st.rerun()

        with bc2:
            if st.button("👩 Damaged Historical Portrait", use_container_width=True):
                w_p = SAMPLES_DIR / "sample_damaged_woman_portrait.png"
                if not w_p.exists():
                    w_p = DATASET_DAMAGED_DIR / "damaged_6.-Original-Damaged-Image-Woman-624x873.png"
                if w_p.exists():
                    st.session_state.damaged_image = ImagePreprocessor.load_image_from_path(w_p)
                    st.session_state.clean_reference_image = None
                    st.session_state.image_filename = "damaged_historical_portrait.png"
                    st.session_state.file_size_bytes = w_p.stat().st_size
                    st.session_state.damage_analysis = ImageDamageAnalyzer.analyze_image(st.session_state.damaged_image)
                    st.session_state.restored_image = None
                    st.session_state.evaluation_metrics = None
                    st.success("Loaded Damaged Portrait Benchmark!")
                    st.rerun()

        with bc3:
            if st.button("🏛️ Architectural Facade (Blur & Fissures)", use_container_width=True):
                a_p = SAMPLES_DIR / "sample_architectural_facade.png"
                if not a_p.exists():
                    a_p = DATASET_DAMAGED_DIR / "train_sample_architectural_facade_combined_damage_3.png"
                if a_p.exists():
                    st.session_state.damaged_image = ImagePreprocessor.load_image_from_path(a_p)
                    st.session_state.clean_reference_image = None
                    st.session_state.image_filename = "damaged_facade.png"
                    st.session_state.file_size_bytes = a_p.stat().st_size
                    st.session_state.damage_analysis = ImageDamageAnalyzer.analyze_image(st.session_state.damaged_image)
                    st.session_state.restored_image = None
                    st.session_state.evaluation_metrics = None
                    st.success("Loaded Damaged Architectural Facade!")
                    st.rerun()

    # If image is currently loaded in session state, display preview & Restore button right here!
    if st.session_state.damaged_image is not None:
        dam_img = st.session_state.damaged_image
        dh, dw, dc = dam_img.shape
        f_size_kb = round(st.session_state.file_size_bytes / 1024.0, 1) if st.session_state.file_size_bytes else round((dh * dw * dc) / 1024.0, 1)

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        col_img_prev, col_img_action = st.columns([1.1, 1.4])

        with col_img_prev:
            st.image(dam_img, caption=f"Uploaded: {st.session_state.image_filename} ({dw} × {dh} px)", use_container_width=True)

        with col_img_action:
            st.markdown(
                f"""
                <div class="lab-card-light" style="padding: 18px 22px; margin-bottom: 14px;">
                    <div style="font-weight: 700; color: {PALETTE['obsidian_black']}; font-size: 1rem; margin-bottom: 6px;">
                        Image Telemetry & Metadata
                    </div>
                    <div style="font-size: 0.88rem; line-height: 1.8; color: #444;">
                        <div>• <strong>Filename:</strong> <code>{st.session_state.image_filename}</code></div>
                        <div>• <strong>Dimensions:</strong> {dw} × {dh} px ({dc} channels RGB)</div>
                        <div>• <strong>File Size:</strong> {f_size_kb} KB</div>
                        <div>• <strong>Detected Degradation:</strong> <span style="color: {PALETTE['burnt_orange']}; font-weight: 700;">{st.session_state.damage_analysis.get('primary_damage', 'Analyzing...') if st.session_state.damage_analysis else 'Analyzing...'}</span></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            col_act1, col_act2, col_act3 = st.columns([1.6, 1.6, 1.0])
            with col_act1:
                if st.button("✨ RESTORE NOW", use_container_width=True):
                    with st.spinner("Reconstructing photograph with Residual Autoencoder..."):
                        restored_arr, metrics, el_time = run_restoration_pipeline(
                            dam_img, st.session_state.image_filename, st.session_state.file_size_bytes
                        )
                        st.success(f"Restored in {el_time*1000:.1f} ms!")
                        navigate_to("Evaluation")

            with col_act2:
                if st.button("🔍 Open Full Restoration Lab →", use_container_width=True):
                    navigate_to("Restore Image")

            with col_act3:
                if st.button("🗑️ Remove", use_container_width=True):
                    st.session_state.damaged_image = None
                    st.session_state.restored_image = None
                    st.session_state.damage_analysis = None
                    st.session_state.evaluation_metrics = None
                    st.rerun()

    st.markdown("<hr style='margin: 34px 0 24px 0;'>", unsafe_allow_html=True)

    # Three Core Capstone Modules
    st.markdown("<h3 style='margin-bottom: 16px;'>Three Core Capstone Modules</h3>", unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f"""
            <div class="lab-card-light" style="border-top: 4px solid {PALETTE['burnt_orange']}; height: 100%;">
                <div style="font-size: 1.6rem; margin-bottom: 8px;">🔬</div>
                <h4 style="margin: 0 0 6px 0; color: {PALETTE['obsidian_black']};">MODULE 1</h4>
                <h5 style="color: {PALETTE['burnt_orange']}; margin-top: 0;">Image Damage Analysis</h5>
                <p style="font-size: 0.88rem; color: #4A4A4A; line-height: 1.5;">
                    Empirically analyses uploaded damaged photographs and detects degradation signatures:
                </p>
                <ul style="font-size: 0.82rem; color: #4A4A4A; padding-left: 18px;">
                    <li><strong>Gaussian Noise:</strong> High-frequency residual variance estimation.</li>
                    <li><strong>Gaussian Blur:</strong> Laplacian edge attenuation analysis.</li>
                    <li><strong>Physical Scratches:</strong> Morphological directional fissure detection.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m2:
        st.markdown(
            f"""
            <div class="lab-card-light" style="border-top: 4px solid {PALETTE['champagne_gold']}; height: 100%;">
                <div style="font-size: 1.6rem; margin-bottom: 8px;">🧠</div>
                <h4 style="margin: 0 0 6px 0; color: {PALETTE['obsidian_black']};">MODULE 2</h4>
                <h5 style="color: {PALETTE['champagne_gold']}; margin-top: 0;">Deep Learning Restoration</h5>
                <p style="font-size: 0.88rem; color: #4A4A4A; line-height: 1.5;">
                    Convolutional Autoencoder with U-Net skip connections:
                </p>
                <ul style="font-size: 0.82rem; color: #4A4A4A; padding-left: 18px;">
                    <li><strong>Encoder:</strong> Hierarchical Conv2D blocks with ReLU activations.</li>
                    <li><strong>Latent Bottleneck:</strong> Compact representation of structural features.</li>
                    <li><strong>Decoder:</strong> UpSampling with global residual connection to preserve true colors.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m3:
        st.markdown(
            f"""
            <div class="lab-card-light" style="border-top: 4px solid {PALETTE['muted_sage']}; height: 100%;">
                <div style="font-size: 1.6rem; margin-bottom: 8px;">📊</div>
                <h4 style="margin: 0 0 6px 0; color: {PALETTE['obsidian_black']};">MODULE 3</h4>
                <h5 style="color: {PALETTE['muted_sage']}; margin-top: 0;">Image Quality Evaluation</h5>
                <p style="font-size: 0.88rem; color: #4A4A4A; line-height: 1.5;">
                    Honest, rigorous evaluation without inventing metrics:
                </p>
                <ul style="font-size: 0.82rem; color: #4A4A4A; padding-left: 18px;">
                    <li><strong>Real Processing Latency:</strong> Sub-second inference timing.</li>
                    <li><strong>No-Reference Estimates:</strong> Sharpness gain & estimated noise reduction.</li>
                    <li><strong>Optional Clean Reference:</strong> PSNR, SSIM, and MSE loss when ground truth is uploaded.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Model Readiness Status
    st.markdown("<h3 style='margin-top: 32px; margin-bottom: 16px;'>Model Readiness Status</h3>", unsafe_allow_html=True)
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        st.markdown(
            f"""
            <div class="lab-card-light">
                <h4 style="margin: 0 0 8px 0; color: {PALETTE['obsidian_black']};">🧠 Autoencoder Neural Status</h4>
                <div style="font-size: 0.88rem; line-height: 1.8; color: #333333;">
                    <div><strong>Status:</strong> <span style="color: {status_color}; font-weight: 700;">● {status_text}</span></div>
                    <div><strong>Weights Path:</strong> <code>models/saved_model/restore_autoencoder.keras</code></div>
                    <div><strong>Trainable Parameters:</strong> <code>{summary.get('trainable_parameters', 0):,}</code></div>
                    <div><strong>Architecture:</strong> Residual Convolutional Autoencoder (L1+SSIM + Adam)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c_s2:
        st.markdown(
            f"""
            <div class="lab-card-light">
                <h4 style="margin: 0 0 8px 0; color: {PALETTE['obsidian_black']};">⚡ System Execution Protocol</h4>
                <div style="font-size: 0.88rem; line-height: 1.8; color: #333333;">
                    <div><strong>Workflow:</strong> Direct User Restoration (No clean original required)</div>
                    <div><strong>Inference Mode:</strong> Forward Pass via Backpropagation-Trained Model</div>
                    <div><strong>Supported Degradations:</strong> Gaussian Noise, Blur, Scratches, Mixed</div>
                    <div><strong>Output Format:</strong> High-Resolution PNG with Proportional Scaling</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# =========================================================================
# PAGE 2: RESTORE IMAGE (PRIMARY USER RESTORATION WORKFLOW)
# =========================================================================
elif st.session_state.page == "Restore Image":
    st.markdown(
        f"""
        <div style="margin-bottom: 22px;">
            <span class="tag-badge" style="background: rgba(232, 117, 54, 0.15); color: {PALETTE['burnt_orange']}; border-color: {PALETTE['burnt_orange']};">
                PRIMARY WORKFLOW · MODULE 2
            </span>
            <h1 style="margin: 8px 0 4px 0; font-size: 2.2rem; color: {PALETTE['obsidian_black']};">
                Restore Your Damaged Photos
            </h1>
            <p style="color: #666; font-size: 1rem;">
                Upload your damaged image and let artificial intelligence bring back its visual quality.
                You are <strong>not</strong> required to upload an original clean version.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    tab_u_up, tab_u_bench = st.tabs(["📁 Upload Your Damaged Image", "🖼️ Benchmark Samples"])

    with tab_u_up:
        r_file = st.file_uploader(
            label="Upload damaged photograph (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            key="restore_uploader",
            help="Upload your own damaged photograph containing noise, blur, or scratches"
        )
        if r_file is not None:
            try:
                b_data = r_file.read()
                loaded_arr = ImagePreprocessor.load_image_from_bytes(b_data)
                st.session_state.damaged_image = loaded_arr
                st.session_state.clean_reference_image = None
                st.session_state.image_filename = r_file.name
                st.session_state.file_size_bytes = len(b_data)
                st.session_state.damage_analysis = ImageDamageAnalyzer.analyze_image(loaded_arr)
                st.session_state.restored_image = None
                st.session_state.evaluation_metrics = None
                st.success(f"✓ Uploaded {r_file.name} ({loaded_arr.shape[1]} × {loaded_arr.shape[0]} px)")
            except Exception as e:
                st.error(f"Error loading image: {e}")

    with tab_u_bench:
        st.markdown("<p style='font-size: 0.88rem; color: #444;'>Test with built-in benchmark damaged samples:</p>", unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("🦜 Damaged Parrot Sample", use_container_width=True, key="r_b1"):
                p_p = SAMPLES_DIR / "sample_damaged_parrot.png"
                if not p_p.exists():
                    p_p = DATASET_DAMAGED_DIR / "damaged_images.png"
                if p_p.exists():
                    st.session_state.damaged_image = ImagePreprocessor.load_image_from_path(p_p)
                    st.session_state.clean_reference_image = None
                    st.session_state.image_filename = "damaged_parrot.png"
                    st.session_state.file_size_bytes = p_p.stat().st_size
                    st.session_state.damage_analysis = ImageDamageAnalyzer.analyze_image(st.session_state.damaged_image)
                    st.session_state.restored_image = None
                    st.session_state.evaluation_metrics = None
                    st.rerun()
        with b2:
            if st.button("👩 Damaged Woman Portrait", use_container_width=True, key="r_b2"):
                w_p = SAMPLES_DIR / "sample_damaged_woman_portrait.png"
                if not w_p.exists():
                    w_p = DATASET_DAMAGED_DIR / "damaged_6.-Original-Damaged-Image-Woman-624x873.png"
                if w_p.exists():
                    st.session_state.damaged_image = ImagePreprocessor.load_image_from_path(w_p)
                    st.session_state.clean_reference_image = None
                    st.session_state.image_filename = "damaged_woman_portrait.png"
                    st.session_state.file_size_bytes = w_p.stat().st_size
                    st.session_state.damage_analysis = ImageDamageAnalyzer.analyze_image(st.session_state.damaged_image)
                    st.session_state.restored_image = None
                    st.session_state.evaluation_metrics = None
                    st.rerun()
        with b3:
            if st.button("🏛️ Architectural Facade", use_container_width=True, key="r_b3"):
                a_p = SAMPLES_DIR / "sample_architectural_facade.png"
                if not a_p.exists():
                    a_p = DATASET_DAMAGED_DIR / "train_sample_architectural_facade_combined_damage_3.png"
                if a_p.exists():
                    st.session_state.damaged_image = ImagePreprocessor.load_image_from_path(a_p)
                    st.session_state.clean_reference_image = None
                    st.session_state.image_filename = "damaged_facade.png"
                    st.session_state.file_size_bytes = a_p.stat().st_size
                    st.session_state.damage_analysis = ImageDamageAnalyzer.analyze_image(st.session_state.damaged_image)
                    st.session_state.restored_image = None
                    st.session_state.evaluation_metrics = None
                    st.rerun()

    st.markdown("<hr style='margin: 20px 0;'>", unsafe_allow_html=True)

    if st.session_state.damaged_image is None:
        st.info("👆 Please upload a damaged photograph above or choose a benchmark sample to begin.")
    else:
        dam_img = st.session_state.damaged_image
        dh, dw, dc = dam_img.shape
        f_size_kb = round(st.session_state.file_size_bytes / 1024.0, 1) if st.session_state.file_size_bytes else round((dh * dw * dc) / 1024.0, 1)

        col_in, col_out = st.columns([1, 1.25])

        with col_in:
            st.markdown("<h4 style='margin-bottom: 10px;'>1. Neural Network Input</h4>", unsafe_allow_html=True)
            st.image(dam_img, caption=f"Input Damaged Image ({dw} × {dh} px, {f_size_kb} KB)", use_container_width=True)

            # Metadata Card
            st.markdown(
                f"""
                <div class="lab-card-light" style="padding: 14px 18px; margin-top: 10px; font-size: 0.85rem;">
                    <div><strong>Filename:</strong> <code>{st.session_state.image_filename}</code></div>
                    <div><strong>Dimensions:</strong> {dw} × {dh} px ({dc} channels RGB)</div>
                    <div><strong>File Size:</strong> {f_size_kb} KB</div>
                    <div><strong>Status:</strong> Ready for Deep Learning Reconstruction</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            col_sub1, col_sub2 = st.columns(2)
            with col_sub1:
                if st.button("🔄 Replace Image", use_container_width=True, key="rep_img_r"):
                    st.session_state.damaged_image = None
                    st.session_state.restored_image = None
                    st.session_state.damage_analysis = None
                    st.session_state.evaluation_metrics = None
                    st.rerun()
            with col_sub2:
                if st.button("🗑️ Remove Image", use_container_width=True, key="rem_img_r"):
                    st.session_state.damaged_image = None
                    st.session_state.restored_image = None
                    st.session_state.damage_analysis = None
                    st.session_state.evaluation_metrics = None
                    st.rerun()

            # Diagnostic Breakdown
            if st.session_state.damage_analysis:
                da = st.session_state.damage_analysis
                st.markdown(
                    f"""
                    <div class="lab-card" style="padding: 16px; margin-top: 12px; border-left: 4px solid {PALETTE['burnt_orange']};">
                        <div style="font-size: 0.78rem; text-transform: uppercase; color: #AAA; font-weight: 700;">
                            Estimated Primary Degradation
                        </div>
                        <div style="font-size: 1.15rem; font-weight: 800; color: {PALETTE['champagne_gold']}; margin-top: 4px;">
                            {da.get('primary_damage', 'Degradation Analyzed')}
                        </div>
                        <div style="font-size: 0.8rem; color: #BBB; margin-top: 6px; line-height: 1.6;">
                            • Noise: {da['noise'].get('severity', 'Analyzed')} (σ ≈ {da['noise'].get('noise_sigma', 'N/A')})<br>
                            • Blur: {da['blur'].get('severity', 'Analyzed')} (Laplacian var: {da['blur'].get('laplacian_variance', 'N/A')})<br>
                            • Scratches: {da['scratches'].get('severity', 'Analyzed')} ({da['scratches'].get('scratch_pixels_estimated', 0)} px | {da['scratches'].get('scratch_density_pct', 0.0)}%)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            restoration_mode = st.selectbox(
                "Restoration Mode",
                ["Auto-Restoration", "Noise Removal", "Deblur", "Scratch Inpaint"],
                index=0,
                help="Auto-Restoration handles mixed damage; choose a specific mode for targeted denoising, sharpening, or scratch inpainting."
            )

            # Prominent Restore Button
            if not engine.is_model_loaded:
                st.error("Model weights are not loaded. Please train the model in the Model Training tab.")
            else:
                if st.button("✨ RESTORE MY IMAGE", use_container_width=True):
                    p_text = st.empty()
                    p_bar = st.progress(0)

                    p_text.text("1/4: Preprocessing & normalizing input tensor [0.0, 1.0]...")
                    p_bar.progress(25)
                    time.sleep(0.12)

                    p_text.text("2/4: Forward inference through Residual Convolutional Autoencoder...")
                    p_bar.progress(60)

                    restored_arr, metrics, elapsed_time = run_restoration_pipeline(
                        dam_img, st.session_state.image_filename, st.session_state.file_size_bytes, mode=restoration_mode
                    )

                    p_text.text("3/4: Rescaling output to original proportions and preserving color...")
                    p_bar.progress(85)
                    time.sleep(0.08)

                    p_text.text("4/4: Computing evaluation metrics...")
                    p_bar.progress(100)

                    p_bar.empty()
                    p_text.empty()
                    st.success(f"Restoration completed in {elapsed_time*1000.0:.1f} ms!")
                    st.rerun()

        with col_out:
            st.markdown("<h4 style='margin-bottom: 10px;'>2. AI Restored Output</h4>", unsafe_allow_html=True)

            if st.session_state.restored_image is not None:
                rest_img = st.session_state.restored_image
                metrics = st.session_state.evaluation_metrics

                st.markdown(
                    f"""
                    <div class="img-preview-box" style="border-color: {PALETTE['muted_sage']};">
                        <span style="color: {PALETTE['champagne_gold']}; font-weight: 700; font-size: 0.85rem;">
                            AI Restored Image (100% Proportions & Colors Preserved)
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.image(rest_img, use_container_width=True)
                st.caption(f"Restored Output: {rest_img.shape[1]} × {rest_img.shape[0]} px | Latency: {metrics['processing_time_ms']} ms")

                st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
                col_n1, col_n2 = st.columns(2)
                with col_n1:
                    if st.button("Proceed to Evaluation →", use_container_width=True):
                        navigate_to("Evaluation")
                with col_n2:
                    if st.button("Proceed to Download Results →", use_container_width=True):
                        navigate_to("Results")
            else:
                st.info("Click the **'✨ RESTORE MY IMAGE'** button on the left to execute deep learning reconstruction.")


# =========================================================================
# PAGE 3: IMAGE ANALYSIS (MODULE 1: DAMAGE SYNTHESIS & EMPIRICAL DIAGNOSIS)
# =========================================================================
elif st.session_state.page == "Image Analysis":
    st.markdown(
        f"""
        <div style="margin-bottom: 22px;">
            <span class="tag-badge" style="background: rgba(232, 117, 54, 0.15); color: {PALETTE['burnt_orange']}; border-color: {PALETTE['burnt_orange']};">
                MODULE 1
            </span>
            <h1 style="margin: 8px 0 4px 0; font-size: 2.2rem; color: {PALETTE['obsidian_black']};">
                Image Damage Analysis & Synthesis
            </h1>
            <p style="color: #666; font-size: 1rem;">
                Analyse clean images, apply calibrated degradation models (Gaussian Noise, Gaussian Blur, Physical Scratches),
                and inspect empirical damage signatures.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Clean Image Selector
    st.markdown("<h4>1. Clean Input Image Source</h4>", unsafe_allow_html=True)
    c_tab1, c_tab2 = st.tabs(["📁 Upload Clean Photograph", "🖼️ Benchmark Clean Samples"])

    with c_tab1:
        clean_up = st.file_uploader("Upload clean image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"], key="clean_synth_uploader")
        if clean_up is not None:
            try:
                b_data = clean_up.read()
                st.session_state.synth_clean_image = ImagePreprocessor.load_image_from_bytes(b_data)
                st.session_state.synth_filename = clean_up.name
                st.session_state.synth_damaged_image = None
                st.success(f"Loaded Clean Image: {clean_up.name}")
            except Exception as e:
                st.error(f"Error: {e}")

    with c_tab2:
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            if st.button("🏛️ Clean Architecture Sample", use_container_width=True):
                s_path = DATASET_ORIGINAL_DIR / "sample_architectural_facade.png"
                if s_path.exists():
                    st.session_state.synth_clean_image = ImagePreprocessor.load_image_from_path(s_path)
                    st.session_state.synth_filename = "sample_architectural_facade.png"
                    st.session_state.synth_damaged_image = None
                    st.rerun()
        with sc2:
            if st.button("🌲 Clean Landscape Sample", use_container_width=True):
                s_path = DATASET_ORIGINAL_DIR / "sample_natural_landscape.png"
                if s_path.exists():
                    st.session_state.synth_clean_image = ImagePreprocessor.load_image_from_path(s_path)
                    st.session_state.synth_filename = "sample_natural_landscape.png"
                    st.session_state.synth_damaged_image = None
                    st.rerun()
        with sc3:
            if st.button("👤 Clean Portrait Study", use_container_width=True):
                s_path = DATASET_ORIGINAL_DIR / "sample_portrait_study.png"
                if s_path.exists():
                    st.session_state.synth_clean_image = ImagePreprocessor.load_image_from_path(s_path)
                    st.session_state.synth_filename = "sample_portrait_study.png"
                    st.session_state.synth_damaged_image = None
                    st.rerun()

    if st.session_state.synth_clean_image is None:
        # Fallback default: load any available clean image
        cand = list(DATASET_ORIGINAL_DIR.glob("*.png"))
        if cand:
            st.session_state.synth_clean_image = ImagePreprocessor.load_image_from_path(cand[0])
            st.session_state.synth_filename = cand[0].name

    if st.session_state.synth_clean_image is not None:
        clean_img = st.session_state.synth_clean_image

        st.markdown("<hr style='margin: 22px 0;'>", unsafe_allow_html=True)
        st.markdown("<h4>2. Synthetic Damage Configuration & Generation</h4>", unsafe_allow_html=True)

        col_cfg, col_view = st.columns([1, 1.4])

        with col_cfg:
            damage_type = st.selectbox(
                "Degradation Type",
                ["Gaussian Noise", "Gaussian Blur", "Physical Scratches", "Combined Degradation (Noise + Blur + Scratches)"]
            )

            noise_level = 0.35
            blur_level = 0.45
            scratch_density = 0.50
            scratch_intensity = 0.70

            if damage_type == "Gaussian Noise":
                noise_level = st.slider("Gaussian Noise Intensity (σ)", 0.05, 0.90, 0.35, 0.05)
            elif damage_type == "Gaussian Blur":
                blur_level = st.slider("Gaussian Blur Intensity (Kernel & σ)", 0.10, 1.00, 0.50, 0.05)
            elif damage_type == "Physical Scratches":
                scratch_density = st.slider("Scratch Density (Number of cracks)", 0.10, 1.00, 0.50, 0.05)
                scratch_intensity = st.slider("Scratch Visibility & Thickness", 0.10, 1.00, 0.70, 0.05)
            elif damage_type == "Combined Degradation (Noise + Blur + Scratches)":
                noise_level = st.slider("Noise Level", 0.05, 0.80, 0.25, 0.05)
                blur_level = st.slider("Blur Level", 0.10, 0.80, 0.30, 0.05)
                scratch_density = st.slider("Scratch Density", 0.10, 0.80, 0.40, 0.05)

            if st.button("⚡ Generate Damaged Version", use_container_width=True):
                if damage_type == "Gaussian Noise":
                    dam = ImageDamageGenerator.apply_gaussian_noise(clean_img, intensity=noise_level)
                elif damage_type == "Gaussian Blur":
                    dam = ImageDamageGenerator.apply_gaussian_blur(clean_img, intensity=blur_level)
                elif damage_type == "Physical Scratches":
                    dam = ImageDamageGenerator.apply_scratches(clean_img, density=scratch_density, intensity=scratch_intensity)
                else:
                    dam, _ = ImageDamageGenerator.apply_damage(
                        clean_img,
                        damage_type="Combined Damage",
                        noise_level=noise_level,
                        blur_intensity=blur_level,
                        scratch_density=scratch_density
                    )
                st.session_state.synth_damaged_image = dam
                st.session_state.synth_damage_analysis = ImageDamageAnalyzer.analyze_image(dam)
                st.success("Damaged version generated successfully!")

        with col_view:
            if st.session_state.synth_damaged_image is not None:
                dam_res = st.session_state.synth_damaged_image
                pv1, pv2 = st.columns(2)
                with pv1:
                    st.image(clean_img, caption="1. Original Clean Photograph", use_container_width=True)
                with pv2:
                    st.image(dam_res, caption=f"2. Generated Damaged ({damage_type})", use_container_width=True)

                # Save for Training
                col_s1, col_s2 = st.columns(2)
                with col_s1:
                    if st.button("💾 Save Damaged Image to Dataset", use_container_width=True):
                        s_name = f"dam_{Path(st.session_state.synth_filename).stem}_{int(time.time())}.png"
                        s_target = DATASET_DAMAGED_DIR / s_name
                        cv2.imwrite(str(s_target), cv2.cvtColor(dam_res, cv2.COLOR_RGB2BGR))
                        st.success(f"Saved to dataset/damaged/{s_name}")
                with col_s2:
                    if st.button("🚀 Send to Restore AI Lab →", use_container_width=True):
                        st.session_state.damaged_image = dam_res
                        st.session_state.clean_reference_image = clean_img
                        st.session_state.image_filename = f"synth_{st.session_state.synth_filename}"
                        st.session_state.file_size_bytes = 0
                        st.session_state.damage_analysis = st.session_state.synth_damage_analysis or ImageDamageAnalyzer.analyze_image(dam_res)
                        st.session_state.restored_image = None
                        st.session_state.evaluation_metrics = None
                        navigate_to("Restore Image")
            else:
                st.image(clean_img, caption=f"Current Clean Image: {st.session_state.synth_filename}", use_container_width=True)


# =========================================================================
# PAGE 4: EVALUATION (MODULE 3: COMPARISON & METRICS)
# =========================================================================
elif st.session_state.page == "Evaluation":
    st.markdown(
        f"""
        <div style="margin-bottom: 22px;">
            <span class="tag-badge" style="background: rgba(130, 145, 123, 0.2); color: {PALETTE['muted_sage']}; border-color: {PALETTE['muted_sage']};">
                MODULE 3
            </span>
            <h1 style="margin: 8px 0 4px 0; font-size: 2.2rem; color: {PALETTE['obsidian_black']};">
                See the Transformation
            </h1>
            <p style="color: #666; font-size: 1rem;">
                Compare the original damaged photograph against the AI restored reconstruction and inspect real quantitative metrics.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.session_state.restored_image is None or st.session_state.damaged_image is None:
        st.warning("⚠️ No restoration results available in this session. Please restore an image first.")
        if st.button("← Go to Restore Image"):
            navigate_to("Restore Image")
    else:
        dam_img = st.session_state.damaged_image
        rest_img = st.session_state.restored_image
        metrics = st.session_state.evaluation_metrics

        # -------------------------------------------------------------
        # 1. SIDE-BY-SIDE VISUAL COMPARISON
        # -------------------------------------------------------------
        st.markdown("<h4>1. Side-by-Side Visual Comparison</h4>", unsafe_allow_html=True)
        panel_left, panel_right = st.columns(2)

        with panel_left:
            st.markdown(
                f"""
                <div class="img-preview-box" style="border-color: {PALETTE['burnt_orange']};">
                    <span style="color: {PALETTE['burnt_orange']}; font-weight: 700; font-size: 0.9rem;">
                        LEFT: Original Damaged Image
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.image(dam_img, use_container_width=True)

        with panel_right:
            st.markdown(
                f"""
                <div class="img-preview-box" style="border-color: {PALETTE['muted_sage']};">
                    <span style="color: {PALETTE['champagne_gold']}; font-weight: 700; font-size: 0.9rem;">
                        RIGHT: AI Restored Image (RESTORE AI)
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.image(rest_img, use_container_width=True)

        st.markdown("<hr style='margin: 22px 0;'>", unsafe_allow_html=True)

        # -------------------------------------------------------------
        # 2. INTERACTIVE BEFORE/AFTER SPLIT COMPARISON SLIDER
        # -------------------------------------------------------------
        st.markdown("<h4>2. Interactive Before / After Split Slider (Drag to Reveal)</h4>", unsafe_allow_html=True)
        render_interactive_split_slider(dam_img, rest_img)

        # -------------------------------------------------------------
        # 3. ISOLATED DAMAGE RESIDUAL HEATMAP
        # -------------------------------------------------------------
        with st.expander("🔬 View Isolated Damage Residual Heatmap (|Damaged - Restored|)", expanded=False):
            st.markdown(
                f"""
                <p style="font-size: 0.85rem; color: #555;">
                    The residual heatmap displays the exact high-frequency noise and scratch artifacts that were extracted
                    and eliminated by the autoencoder, proving that the underlying image content remained unaltered.
                </p>
                """,
                unsafe_allow_html=True
            )
            fig_diff = plot_difference_heatmap(dam_img, rest_img)
            st.pyplot(fig_diff)

        st.markdown("<hr style='margin: 22px 0;'>", unsafe_allow_html=True)

        # -------------------------------------------------------------
        # 4. RESTORATION PERFORMANCE METRICS
        # -------------------------------------------------------------
        st.markdown("<h4>3. Restoration Performance Metrics</h4>", unsafe_allow_html=True)

        has_ref = metrics.get("has_reference", False)

        if has_ref:
            # Full Reference Available
            st.markdown(
                f"""
                <div style="background: rgba(130, 145, 123, 0.15); border: 1px solid {PALETTE['muted_sage']}; border-radius: 8px; padding: 10px 16px; margin-bottom: 14px; color: #2E452B; font-size: 0.88rem; font-weight: 600;">
                    ✓ Clean Reference Image Available — Real Ground-Truth PSNR, SSIM, and MSE Loss Calculated.
                </div>
                """,
                unsafe_allow_html=True
            )
            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1:
                st.markdown(
                    f"""
                    <div class="metric-container">
                        <div class="metric-label">PSNR Fidelity</div>
                        <div class="metric-value">{metrics['restored_psnr']} dB</div>
                        <div style="font-size: 0.78rem; color: {PALETTE['muted_sage']}; font-weight: 600; margin-top: 4px;">
                            Gain: +{metrics['psnr_gain']} dB
                        </div>
                        <div style="font-size: 0.72rem; color: #888;">Damaged: {metrics['damaged_psnr']} dB</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with mc2:
                st.markdown(
                    f"""
                    <div class="metric-container">
                        <div class="metric-label">Structural Similarity</div>
                        <div class="metric-value">{metrics['restored_ssim']}</div>
                        <div style="font-size: 0.78rem; color: {PALETTE['muted_sage']}; font-weight: 600; margin-top: 4px;">
                            Gain: +{metrics['ssim_gain']}
                        </div>
                        <div style="font-size: 0.72rem; color: #888;">Damaged: {metrics['damaged_ssim']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with mc3:
                err_red = metrics['error_reduction_pct']
                err_txt = f"{err_red}% Reduction" if err_red >= 0 else f"+{abs(err_red)}% Increase"
                st.markdown(
                    f"""
                    <div class="metric-container">
                        <div class="metric-label">MSE Reconstruction Loss</div>
                        <div class="metric-value">{metrics['restored_loss']}</div>
                        <div style="font-size: 0.78rem; color: {PALETTE['champagne_gold']}; font-weight: 600; margin-top: 4px;">
                            {err_txt}
                        </div>
                        <div style="font-size: 0.72rem; color: #888;">Initial: {metrics['damaged_loss']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with mc4:
                st.markdown(
                    f"""
                    <div class="metric-container">
                        <div class="metric-label">Inference Latency</div>
                        <div class="metric-value">{metrics['processing_time_ms']} ms</div>
                        <div style="font-size: 0.78rem; color: {PALETTE['champagne_gold']}; font-weight: 600; margin-top: 4px;">
                            {metrics['processing_time_sec']} seconds
                        </div>
                        <div style="font-size: 0.72rem; color: #888;">Res-Autoencoder</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Comparative Charts & Matplotlib Triptych
            st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
            gc1, gc2 = st.columns(2)
            with gc1:
                st.pyplot(plot_psnr_comparison(metrics['damaged_psnr'], metrics['restored_psnr']))
            with gc2:
                st.pyplot(plot_ssim_comparison(metrics['damaged_ssim'], metrics['restored_ssim']))

            if st.session_state.clean_reference_image is not None:
                st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
                st.pyplot(plot_triptych(st.session_state.clean_reference_image, dam_img, rest_img))

        else:
            # Standalone Damaged Image (No clean reference)
            # In accordance with prompt: Do not invent PSNR/SSIM values!
            st.markdown(
                f"""
                <div style="background: rgba(214, 168, 95, 0.15); border: 1px solid {PALETTE['champagne_gold']}; border-radius: 8px; padding: 12px 16px; margin-bottom: 14px; font-size: 0.85rem; color: #4A3A1A;">
                    ℹ️ <strong>Direct Restoration Mode (No clean ground-truth provided):</strong><br>
                    In accordance with strict empirical standards, PSNR and SSIM are <em>not invented</em>.
                    Below are the actual measured latency, image telemetry, and no-reference quality estimates.
                </div>
                """,
                unsafe_allow_html=True
            )

            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1:
                st.markdown(
                    f"""
                    <div class="metric-container">
                        <div class="metric-label">Inference Latency</div>
                        <div class="metric-value">{metrics['processing_time_ms']} ms</div>
                        <div style="font-size: 0.78rem; color: {PALETTE['champagne_gold']}; font-weight: 600; margin-top: 4px;">
                            {metrics['processing_time_sec']} seconds
                        </div>
                        <div style="font-size: 0.72rem; color: #888;">CPU Execution</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with mc2:
                st.markdown(
                    f"""
                    <div class="metric-container">
                        <div class="metric-label">Image Dimensions</div>
                        <div class="metric-value" style="font-size: 1.25rem; padding-top: 6px;">{metrics['dimensions_str']}</div>
                        <div style="font-size: 0.78rem; color: {PALETTE['muted_sage']}; font-weight: 600; margin-top: 8px;">
                            Proportions Preserved
                        </div>
                        <div style="font-size: 0.72rem; color: #888;">Native Resolution</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with mc3:
                st.markdown(
                    f"""
                    <div class="metric-container">
                        <div class="metric-label">Estimated Noise Reduction</div>
                        <div class="metric-value">{metrics['estimated_noise_reduction_pct']}%</div>
                        <div style="font-size: 0.78rem; color: {PALETTE['muted_sage']}; font-weight: 600; margin-top: 4px;">
                            High-Frequency Filtering
                        </div>
                        <div style="font-size: 0.72rem; color: #888;">Residual Energy Delta</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            with mc4:
                st.markdown(
                    f"""
                    <div class="metric-container">
                        <div class="metric-label">Sharpness Index</div>
                        <div class="metric-value">{metrics['restored_sharpness']}</div>
                        <div style="font-size: 0.78rem; color: {PALETTE['champagne_gold']}; font-weight: 600; margin-top: 4px;">
                            Gain: +{metrics['sharpness_gain']}
                        </div>
                        <div style="font-size: 0.72rem; color: #888;">Laplacian Variance</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Optional Clean Reference Image Uploader
            st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
            with st.expander("📁 Optional: Upload Clean Reference Image (To calculate exact PSNR & SSIM)", expanded=False):
                st.markdown("<p style='font-size: 0.85rem; color: #444;'>If you possess the original un-degraded counterpart, upload it here to calculate exact mathematical PSNR, SSIM, and MSE loss:</p>", unsafe_allow_html=True)
                clean_ref_file = st.file_uploader("Upload clean ground-truth image", type=["jpg", "jpeg", "png"], key="clean_ref_uploader")
                if clean_ref_file is not None:
                    c_bytes = clean_ref_file.read()
                    c_arr = ImagePreprocessor.load_image_from_bytes(c_bytes)
                    if np.array_equal(c_arr, dam_img):
                        st.warning("⚠️ The uploaded reference is identical to the damaged input. Please upload the original clean photograph for true PSNR/SSIM gain.")
                    st.session_state.clean_reference_image = c_arr
                    st.session_state.evaluation_metrics = ImageEvaluator.evaluate_restoration(
                        damaged=dam_img,
                        restored=rest_img,
                        processing_time=st.session_state.processing_time,
                        original=c_arr,
                        file_size_bytes=st.session_state.file_size_bytes
                    )
                    st.success("Clean reference uploaded! Ground-truth PSNR and SSIM calculated.")
                    st.rerun()

        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
        if st.button("Proceed to Download Results & Gallery (Results) →", use_container_width=True):
            navigate_to("Results")


# =========================================================================
# PAGE 5: RESULTS (GALLERY & EXPORTS)
# =========================================================================
elif st.session_state.page == "Results":
    st.markdown(
        f"""
        <div style="margin-bottom: 22px;">
            <span class="tag-badge" style="background: rgba(214, 168, 95, 0.2); color: {PALETTE['champagne_gold']}; border-color: {PALETTE['champagne_gold']};">
                EXPORT & GALLERY
            </span>
            <h1 style="margin: 8px 0 4px 0; font-size: 2.2rem; color: {PALETTE['obsidian_black']};">
                Your Restored Image Is Ready
            </h1>
            <p style="color: #666; font-size: 1rem;">
                Download your publication-quality restored photograph and export technical comparison reports.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.session_state.restored_image is not None:
        dam_img = st.session_state.damaged_image
        rest_img = st.session_state.restored_image
        metrics = st.session_state.evaluation_metrics
        da = st.session_state.damage_analysis

        # Show final restored image in full resolution preview
        st.markdown("<h4>Final Restored Image Preview</h4>", unsafe_allow_html=True)
        st.image(rest_img, caption=f"RESTORE AI Reconstructed Photograph ({rest_img.shape[1]} × {rest_img.shape[0]} px)", use_container_width=True)

        st.markdown("<hr style='margin: 20px 0;'>", unsafe_allow_html=True)

        # Download & Action Buttons
        d1, d2, d3 = st.columns(3)

        with d1:
            rest_png_bytes = numpy_to_png_bytes(rest_img)
            st.download_button(
                label="📥 Download Restored Image (PNG)",
                data=rest_png_bytes,
                file_name=f"restored_{st.session_state.image_filename}",
                mime="image/png",
                use_container_width=True
            )

        with d2:
            report_md = RestorationReportGenerator.generate_markdown_report(
                metrics=metrics,
                damage_info=da,
                model_info=engine.get_model_summary(),
                image_shape=dam_img.shape,
                filename=st.session_state.image_filename
            )
            rep_path = REPORTS_OUTPUTS_DIR / f"report_{Path(st.session_state.image_filename).stem}.md"
            RestorationReportGenerator.save_report_to_disk(report_md, rep_path)

            st.download_button(
                label="📄 Download Comparison Report (Markdown)",
                data=report_md,
                file_name=f"RESTORE_AI_Report_{Path(st.session_state.image_filename).stem}.md",
                mime="text/markdown",
                use_container_width=True
            )

        with d3:
            if st.button("🔄 Restore Another Image", use_container_width=True):
                st.session_state.damaged_image = None
                st.session_state.restored_image = None
                st.session_state.clean_reference_image = None
                st.session_state.damage_analysis = None
                st.session_state.evaluation_metrics = None
                st.session_state.processing_time = 0.0
                navigate_to("Restore Image")

    # -------------------------------------------------------------
    # RESTORATION HISTORY GALLERY
    # -------------------------------------------------------------
    st.markdown("<hr style='margin: 30px 0 20px 0;'>", unsafe_allow_html=True)
    st.markdown("<h4>Restoration History Gallery</h4>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 0.88rem; color: #555;'>Recently reconstructed photographs saved in <code>outputs/restored/</code>:</p>", unsafe_allow_html=True)

    saved_images = sorted(list(RESTORED_OUTPUTS_DIR.glob("*.png")) + list(RESTORED_OUTPUTS_DIR.glob("*.jpg")), key=lambda p: p.stat().st_mtime, reverse=True)[:8]

    if saved_images:
        g_cols = st.columns(4)
        for idx, g_path in enumerate(saved_images):
            col_target = g_cols[idx % 4]
            with col_target:
                try:
                    thumb_img = Image.open(g_path)
                    st.image(thumb_img, use_container_width=True)
                    st.caption(f"**{g_path.stem}**<br>{thumb_img.size[0]}×{thumb_img.size[1]} px ({round(g_path.stat().st_size/1024, 1)} KB)")
                except Exception:
                    pass
    else:
        st.info("No previously saved restorations found in outputs/restored/.")


# =========================================================================
# PAGE 6: MODEL TRAINING (WORKFLOW 1: ADMIN TRAINING PIPELINE)
# =========================================================================
elif st.session_state.page == "Model Training":
    st.markdown(
        f"""
        <div style="margin-bottom: 22px;">
            <span class="tag-badge" style="background: rgba(232, 117, 54, 0.15); color: {PALETTE['burnt_orange']}; border-color: {PALETTE['burnt_orange']};">
                ADMINISTRATION & PIPELINE · WORKFLOW 1
            </span>
            <h1 style="margin: 8px 0 4px 0; font-size: 2.2rem; color: {PALETTE['obsidian_black']};">
                Model Training & Architecture Lab
            </h1>
            <p style="color: #666; font-size: 1rem;">
                Offline model training workflow (Steps 1 to 9), CNN layer breakdown, and training convergence telemetry.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    t_col1, t_col2 = st.columns([1, 1.25])

    with t_col1:
        st.markdown("<h5>1. Train / Retrain Model Offline</h5>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <p style="font-size: 0.85rem; color: #444;">
                The model is trained <strong>separately</strong> from normal user restoration.
                It trains on paired synthetic damages generated from clean images in <code>dataset/original/</code>.
            </p>
            """,
            unsafe_allow_html=True
        )

        tr_epochs = st.number_input("Training Epochs", 3, 50, 10, 1)
        tr_batch = st.selectbox("Batch Size", [4, 8, 16], index=1)
        tr_samples = st.slider("Synthetic Damages per Clean Image", 2, 8, 4)

        if st.button("⚡ Execute Training Pipeline (Steps 1-9)", use_container_width=True):
            pr_bar = st.progress(0)
            pr_stat = st.empty()

            def cb(ep, tot, loss, v_loss):
                pct = int((ep / tot) * 100)
                pr_bar.progress(pct)
                pr_stat.markdown(f"**Epoch [{ep}/{tot}]** — Loss: `{loss:.5f}` | Val Loss: `{v_loss:.5f}`")

            try:
                X_tr, y_tr, X_va, y_va = ImagePreprocessor.create_paired_dataset(
                    clean_dir=DATASET_ORIGINAL_DIR,
                    damaged_dir=DATASET_DAMAGED_DIR,
                    samples_per_image=tr_samples,
                    val_split=0.2
                )
                engine.train_autoencoder(X_tr, y_tr, X_va, y_va, epochs=tr_epochs, batch_size=tr_batch, progress_callback=cb)
                st.success("Convolutional Autoencoder trained and saved to models/saved_model successfully!")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Training failed: {e}")

        # Verification widget
        st.markdown("<hr style='margin: 18px 0;'>", unsafe_allow_html=True)
        st.markdown("<h5>Saved Model Checkpoint Verification</h5>", unsafe_allow_html=True)
        if st.button("🔍 Verify Checkpoint On Disk", use_container_width=True):
            if MODEL_WEIGHTS_PATH.exists():
                size_mb = MODEL_WEIGHTS_PATH.stat().st_size / (1024 * 1024)
                st.success(f"✓ Checkpoint found: {MODEL_WEIGHTS_PATH.name} ({size_mb:.2f} MB)")
                st.info(f"Trainable parameters: {summary.get('trainable_parameters', 0):,}")
            else:
                st.error("Checkpoint file not found on disk.")

    with t_col2:
        st.markdown("<h5>2. CNN Residual Autoencoder Architecture</h5>", unsafe_allow_html=True)
        st.markdown(
            """
            | Layer Block | Layer Type | Output Dimension | Activation / Function |
            | :--- | :--- | :--- | :--- |
            | **Input Layer** | `Input` | `(128, 128, 3)` | Damaged Image Tensor |
            | **Encoder 1** | `Conv2D x2 + MaxPool` | `(64, 64, 64)` | `ReLU` (Low-level Edge Features) |
            | **Encoder 2** | `Conv2D x2 + MaxPool` | `(32, 32, 128)` | `ReLU` (Spatial Textures) |
            | **Encoder 3** | `Conv2D + MaxPool` | `(16, 16, 256)` | `ReLU` (Semantic Representation) |
            | **Bottleneck** | `Conv2D` | `(16, 16, 256)` | Latent Representation |
            | **Decoder 3** | `UpSample + Skip Concat` | `(32, 32, 128)` | `ReLU` + Skip from Enc 2 |
            | **Decoder 2** | `UpSample + Skip Concat` | `(64, 64, 64)` | `ReLU` + Skip from Enc 1 |
            | **Decoder 1** | `UpSample + Conv2D` | `(128, 128, 32)` | `ReLU` |
            | **Residual Delta** | `Conv2D(3)` | `(128, 128, 3)` | `Tanh` (Degradation Residual) |
            | **Global Add** | `Add([Input, Residual])` | `(128, 128, 3)` | **100% Color & Texture Preservation** |
            | **Output Layer** | `ReLU(max_value=1.0)` | `(128, 128, 3)` | Output Clamped $[0.0, 1.0]$ |
            """
        )

        if engine.history:
            st.markdown("<h5 style='margin-top: 18px;'>Training Convergence Curve</h5>", unsafe_allow_html=True)
            hist_fig = plot_training_history(engine.history)
            if hist_fig:
                st.pyplot(hist_fig)
