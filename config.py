"""
Configuration and Global Settings for RESTORE AI
Deep Generative Learning for Damaged Image Restoration and Reconstruction
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent

# Dataset Directories
DATASET_DIR = BASE_DIR / "dataset"
DATASET_ORIGINAL_DIR = DATASET_DIR / "original"
DATASET_DAMAGED_DIR = DATASET_DIR / "damaged"

# Model Directories
MODELS_DIR = BASE_DIR / "models"
SAVED_MODEL_DIR = MODELS_DIR / "saved_model"
MODEL_WEIGHTS_PATH = SAVED_MODEL_DIR / "restore_autoencoder.keras"
MODEL_HISTORY_PATH = SAVED_MODEL_DIR / "training_history.json"

# Output Directories
OUTPUTS_DIR = BASE_DIR / "outputs"
RESTORED_OUTPUTS_DIR = OUTPUTS_DIR / "restored"
REPORTS_OUTPUTS_DIR = OUTPUTS_DIR / "reports"

# Sample Benchmark Images Directory
SAMPLES_DIR = BASE_DIR / "samples"

# Ensure essential directories exist
for directory in [
    DATASET_DIR,
    DATASET_ORIGINAL_DIR,
    DATASET_DAMAGED_DIR,
    MODELS_DIR,
    SAVED_MODEL_DIR,
    OUTPUTS_DIR,
    RESTORED_OUTPUTS_DIR,
    REPORTS_OUTPUTS_DIR,
    SAMPLES_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

# Deep Learning Hyperparameters
IMAGE_HEIGHT = 128
IMAGE_WIDTH = 128
IMAGE_CHANNELS = 3
TARGET_IMAGE_SIZE = (IMAGE_HEIGHT, IMAGE_WIDTH)
DEFAULT_BATCH_SIZE = 8
DEFAULT_EPOCHS = 20
DEFAULT_LEARNING_RATE = 0.001

# OBSIDIAN & AMBER Theme Palette
PALETTE = {
    "obsidian_black": "#171717",
    "champagne_gold": "#D6A85F",
    "burnt_orange": "#E87536",
    "warm_ivory": "#F4EBDD",
    "muted_sage": "#82917B",
    "charcoal_grey": "#292929",
    "pure_white": "#FFFFFF",
    "card_dark": "#1F1F1F",
    "border_gold": "rgba(214, 168, 95, 0.35)",
}

# Streamlit Custom Styling Injector
CUSTOM_CSS = f"""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* Global Root Styling */
    html, body, [class*="st-"] {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    .stApp {{
        background-color: {PALETTE['warm_ivory']};
        color: {PALETTE['obsidian_black']};
    }}

    /* Sidebar Styling */
    [data-testid="stSidebar"] {{
        background-color: {PALETTE['obsidian_black']} !important;
        border-right: 1px solid rgba(214, 168, 95, 0.2);
    }}

    [data-testid="stSidebar"] * {{
        color: {PALETTE['warm_ivory']} !important;
    }}

    [data-testid="stSidebar"] hr {{
        border-color: rgba(214, 168, 95, 0.25) !important;
    }}

    /* Radio buttons / Navigation in sidebar */
    [data-testid="stSidebar"] .stRadio label {{
        font-weight: 500;
        font-size: 0.95rem;
    }}

    /* Header styling */
    h1, h2, h3, h4 {{
        color: {PALETTE['obsidian_black']};
        font-weight: 700;
        letter-spacing: -0.02em;
    }}

    /* Gold accent headers inside cards */
    .gold-text {{
        color: {PALETTE['champagne_gold']} !important;
    }}

    .burnt-orange-text {{
        color: {PALETTE['burnt_orange']} !important;
    }}

    .muted-sage-text {{
        color: {PALETTE['muted_sage']} !important;
    }}

    /* Research Lab Cards */
    .lab-card {{
        background: {PALETTE['charcoal_grey']};
        color: {PALETTE['warm_ivory']};
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        border: 1px solid {PALETTE['border_gold']};
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.12);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}

    .lab-card:hover {{
        border-color: {PALETTE['champagne_gold']};
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(214, 168, 95, 0.15);
    }}

    .lab-card-light {{
        background: #FFFFFF;
        color: {PALETTE['obsidian_black']};
        border-radius: 12px;
        padding: 22px;
        margin-bottom: 18px;
        border: 1px solid rgba(214, 168, 95, 0.35);
        box-shadow: 0 4px 15px rgba(23, 23, 23, 0.05);
    }}

    /* Metric Badges */
    .metric-container {{
        background: {PALETTE['obsidian_black']};
        border: 1px solid {PALETTE['champagne_gold']};
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
        color: {PALETTE['warm_ivory']};
    }}

    .metric-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.85rem;
        font-weight: 700;
        color: {PALETTE['champagne_gold']};
        margin-top: 4px;
    }}

    .metric-label {{
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #A3A3A3;
        font-weight: 600;
    }}

    /* Buttons */
    .stButton>button {{
        background-color: {PALETTE['burnt_orange']} !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        font-size: 0.95rem !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 3px 10px rgba(232, 117, 54, 0.35) !important;
    }}

    .stButton>button:hover {{
        background-color: #d16225 !important;
        box-shadow: 0 5px 15px rgba(232, 117, 54, 0.5) !important;
        transform: translateY(-1px);
    }}

    /* Download Buttons */
    .stDownloadButton>button {{
        background-color: {PALETTE['obsidian_black']} !important;
        color: {PALETTE['champagne_gold']} !important;
        border: 1px solid {PALETTE['champagne_gold']} !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        padding: 8px 20px !important;
        transition: all 0.2s ease !important;
    }}

    .stDownloadButton>button:hover {{
        background-color: {PALETTE['charcoal_grey']} !important;
        color: #FFFFFF !important;
        border-color: #FFFFFF !important;
    }}

    /* Progress bar */
    .stProgress > div > div > div > div {{
        background-color: {PALETTE['burnt_orange']} !important;
    }}

    /* Success Alert */
    .custom-success {{
        background-color: rgba(130, 145, 123, 0.2);
        border: 1px solid {PALETTE['muted_sage']};
        border-radius: 8px;
        padding: 14px 18px;
        color: #2F3E2C;
        font-weight: 500;
        margin: 12px 0;
    }}

    /* Info Badge */
    .tag-badge {{
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(214, 168, 95, 0.2);
        color: {PALETTE['obsidian_black']};
        border: 1px solid {PALETTE['champagne_gold']};
    }}

    /* Image Preview Container */
    .img-preview-box {{
        background-color: {PALETTE['charcoal_grey']};
        padding: 12px;
        border-radius: 10px;
        border: 1px solid rgba(214, 168, 95, 0.3);
        text-align: center;
    }}

    /* Status indicator */
    .status-dot {{
        height: 10px;
        width: 10px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 6px;
    }}
    .status-active {{ background-color: {PALETTE['muted_sage']}; }}
    .status-warning {{ background-color: {PALETTE['champagne_gold']}; }}
    .status-idle {{ background-color: #888888; }}
</style>
"""

