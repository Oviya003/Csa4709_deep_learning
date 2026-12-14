"""
Visualization Module for RESTORE AI
Generates publication-quality charts and comparison figures styled with
the Obsidian & Amber theme palette.
"""

from typing import Dict, Any, Optional
import matplotlib.pyplot as plt
import numpy as np

from config import PALETTE


def configure_matplotlib_theme():
    """Applies Obsidian & Amber design system to matplotlib."""
    plt.rcParams.update({
        "figure.facecolor": PALETTE["charcoal_grey"],
        "axes.facecolor": PALETTE["obsidian_black"],
        "axes.edgecolor": PALETTE["champagne_gold"],
        "axes.labelcolor": PALETTE["warm_ivory"],
        "xtick.color": PALETTE["warm_ivory"],
        "ytick.color": PALETTE["warm_ivory"],
        "text.color": PALETTE["warm_ivory"],
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "grid.color": PALETTE["champagne_gold"],
        "grid.linestyle": "--",
        "grid.alpha": 0.25,
    })


def plot_psnr_comparison(damaged_psnr: float, restored_psnr: float) -> plt.Figure:
    """
    Renders bar chart comparing Peak Signal-to-Noise Ratio (PSNR in dB).
    """
    configure_matplotlib_theme()
    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=150)
    
    categories = ["Damaged Image", "Restored Image"]
    values = [damaged_psnr, restored_psnr]
    colors = [PALETTE["burnt_orange"], PALETTE["champagne_gold"]]
    
    bars = ax.bar(categories, values, color=colors, width=0.5, edgecolor=PALETTE["warm_ivory"], linewidth=1)
    ax.set_ylabel("PSNR (dB)", fontsize=11, fontweight="bold")
    ax.set_title("Peak Signal-to-Noise Ratio Comparison", fontsize=12, fontweight="bold", pad=12, color=PALETTE["warm_ivory"])
    
    # Label values on top of bars
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.5,
            f"{h:.2f} dB",
            ha="center",
            va="bottom",
            color=PALETTE["warm_ivory"],
            fontweight="bold",
            fontsize=10
        )
        
    ax.set_ylim(0, max(values) * 1.25)
    ax.grid(axis="y")
    plt.tight_layout()
    return fig


def plot_ssim_comparison(damaged_ssim: float, restored_ssim: float) -> plt.Figure:
    """
    Renders bar chart comparing Structural Similarity Index (SSIM).
    """
    configure_matplotlib_theme()
    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=150)
    
    categories = ["Damaged Image", "Restored Image"]
    values = [damaged_ssim, restored_ssim]
    colors = [PALETTE["burnt_orange"], PALETTE["muted_sage"]]
    
    bars = ax.bar(categories, values, color=colors, width=0.5, edgecolor=PALETTE["warm_ivory"], linewidth=1)
    ax.set_ylabel("SSIM (0.0 to 1.0)", fontsize=11, fontweight="bold")
    ax.set_title("Structural Similarity Index (SSIM) Comparison", fontsize=12, fontweight="bold", pad=12, color=PALETTE["warm_ivory"])
    
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.02,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            color=PALETTE["warm_ivory"],
            fontweight="bold",
            fontsize=10
        )
        
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y")
    plt.tight_layout()
    return fig


def plot_combined_metric_comparison(
    damaged_psnr: float,
    restored_psnr: float,
    damaged_ssim: float,
    restored_ssim: float
) -> plt.Figure:
    """
    Renders dual subplot comparison for PSNR and SSIM.
    """
    configure_matplotlib_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    # Subplot 1: PSNR
    categories = ["Damaged", "Restored"]
    p_vals = [damaged_psnr, restored_psnr]
    p_bars = ax1.bar(categories, p_vals, color=[PALETTE["burnt_orange"], PALETTE["champagne_gold"]], width=0.45)
    ax1.set_ylabel("PSNR (dB)", fontsize=10, fontweight="bold")
    ax1.set_title("PSNR Fidelity (dB)", fontsize=11, fontweight="bold", pad=10)
    for b in p_bars:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2.0, h + 0.5, f"{h:.2f} dB", ha="center", va="bottom", fontweight="bold", color=PALETTE["warm_ivory"])
    ax1.set_ylim(0, max(p_vals) * 1.25)
    ax1.grid(axis="y")

    # Subplot 2: SSIM
    s_vals = [damaged_ssim, restored_ssim]
    s_bars = ax2.bar(categories, s_vals, color=[PALETTE["burnt_orange"], PALETTE["muted_sage"]], width=0.45)
    ax2.set_ylabel("SSIM Score", fontsize=10, fontweight="bold")
    ax2.set_title("Structural Similarity (SSIM)", fontsize=11, fontweight="bold", pad=10)
    for b in s_bars:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2.0, h + 0.02, f"{h:.4f}", ha="center", va="bottom", fontweight="bold", color=PALETTE["warm_ivory"])
    ax2.set_ylim(0, 1.15)
    ax2.grid(axis="y")

    plt.tight_layout()
    return fig


def plot_training_history(history: Dict[str, Any]) -> Optional[plt.Figure]:
    """
    Renders loss curves over training epochs.
    """
    if not history or "loss" not in history:
        return None
        
    configure_matplotlib_theme()
    train_loss = history["loss"]
    val_loss = history.get("val_loss", [])
    epochs = range(1, len(train_loss) + 1)
    
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(epochs, train_loss, label="Training Loss", color=PALETTE["burnt_orange"], linewidth=2.4, marker="o", markersize=4)
    
    if val_loss and len(val_loss) == len(train_loss):
        ax.plot(epochs, val_loss, label="Validation Loss", color=PALETTE["champagne_gold"], linewidth=2.4, linestyle="--", marker="s", markersize=4)
        
    ax.set_title("Autoencoder Training & Validation Loss", fontsize=12, fontweight="bold", pad=12, color=PALETTE["warm_ivory"])
    ax.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax.set_ylabel("Reconstruction Loss", fontsize=11, fontweight="bold")
    ax.legend(facecolor=PALETTE["charcoal_grey"], edgecolor=PALETTE["champagne_gold"])
    ax.grid(True)
    
    plt.tight_layout()
    return fig


def plot_triptych(original: np.ndarray, damaged: np.ndarray, restored: np.ndarray) -> plt.Figure:
    """
    Creates a side-by-side triptych image figure: Original | Damaged | Restored.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), dpi=150)
    fig.patch.set_facecolor(PALETTE["charcoal_grey"])

    titles = ["1. Original Image", "2. Damaged Image", "3. Restored Output"]
    images = [original, damaged, restored]
    colors = [PALETTE["warm_ivory"], PALETTE["burnt_orange"], PALETTE["champagne_gold"]]

    for ax, img, title, c in zip(axes, images, titles, colors):
        ax.imshow(img)
        ax.set_title(title, fontsize=12, fontweight="bold", color=c, pad=8)
        ax.axis("off")

    plt.tight_layout()
    return fig


def plot_difference_heatmap(damaged: np.ndarray, restored: np.ndarray) -> plt.Figure:
    """
    Renders an Amber Residual Heatmap showing the exact noise and scratch artifacts
    eliminated by the autoencoder (|Damaged - Restored|).
    """
    import cv2
    if damaged.shape != restored.shape:
        restored = cv2.resize(restored, (damaged.shape[1], damaged.shape[0]))
        
    diff = np.abs(damaged.astype(np.float32) - restored.astype(np.float32))
    diff_mag = np.mean(diff, axis=-1)
    # Boost visibility for demonstration
    diff_norm = np.clip(diff_mag * 2.5, 0, 255).astype(np.uint8)

    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=150)
    fig.patch.set_facecolor(PALETTE["charcoal_grey"])
    ax.set_facecolor(PALETTE["obsidian_black"])

    cax = ax.imshow(diff_norm, cmap="inferno")
    ax.set_title("Eliminated Damage Residual Heatmap (|Damaged - Restored|)", fontsize=11, fontweight="bold", color=PALETTE["champagne_gold"], pad=10)
    ax.axis("off")

    cbar = fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Artifact Magnitude (Extracted Noise / Scratches)", color=PALETTE["warm_ivory"], fontsize=9)
    cbar.ax.yaxis.set_tick_params(color=PALETTE["warm_ivory"])
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color=PALETTE["warm_ivory"])

    plt.tight_layout()
    return fig
