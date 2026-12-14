"""
Sample Image Generator for RESTORE AI
Generates rich, clean benchmark images for the initial dataset and demonstration.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

from config import DATASET_ORIGINAL_DIR, SAMPLES_DIR


def generate_benchmark_samples():
    """Generates 5 diverse high-fidelity synthetic benchmark images."""
    DATASET_ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    h, w = 384, 384

    # Sample 1: Architectural Geometric Facade (Rich edges, gradients, and warm tones)
    img1 = np.zeros((h, w, 3), dtype=np.uint8)
    # Warm amber gradient background
    for y in range(h):
        r = int(214 - (y / h) * 120)
        g = int(168 - (y / h) * 110)
        b = int(95 - (y / h) * 60)
        img1[y, :, :] = [r, g, b]
    # Architectural grid lines and pillars
    for x in range(20, w, 40):
        cv2.line(img1, (x, 50), (x, h - 30), (41, 41, 41), 4)
    # Arches
    for cx in range(60, w - 40, 80):
        cv2.circle(img1, (cx, 160), 32, (232, 117, 54), -1)
        cv2.circle(img1, (cx, 160), 24, (244, 235, 221), -1)
        cv2.rectangle(img1, (cx - 24, 160), (cx + 24, h - 30), (244, 235, 221), -1)
    cv2.putText(img1, "ARCHITECTURAL LAB", (30, 40), cv2.FONT_HERSHEY_DUPLEX, 0.7, (23, 23, 23), 2)

    # Sample 2: Scientific Microstructure / Mandala Harmonics (High-frequency details)
    img2 = np.zeros((h, w, 3), dtype=np.uint8)
    center = (w // 2, h // 2)
    for r in range(150, 10, -8):
        color = (
            int(130 + 100 * np.sin(r * 0.1)),
            int(145 + 90 * np.cos(r * 0.12)),
            int(123 + 80 * np.sin(r * 0.08))
        )
        cv2.circle(img2, center, r, color, 3)
        # Petals / radiating spokes
        for deg in range(0, 360, 30):
            rad = np.deg2rad(deg)
            ex = int(center[0] + r * np.cos(rad))
            ey = int(center[1] + r * np.sin(rad))
            cv2.line(img2, center, (ex, ey), (214, 168, 95), 1)

    # Sample 3: Natural Landscape Silhouette (Smooth sky, jagged mountains, trees)
    img3 = np.zeros((h, w, 3), dtype=np.uint8)
    # Twilight sky gradient
    for y in range(h):
        ratio = y / h
        r = int(232 * (1 - ratio) + 23 * ratio)
        g = int(117 * (1 - ratio) + 23 * ratio)
        b = int(54 * (1 - ratio) + 80 * ratio)
        img3[y, :, :] = [r, g, b]
    # Distant mountains
    pts_mountains = np.array([[0, 240], [70, 180], [150, 220], [230, 160], [310, 210], [w, 170], [w, h], [0, h]], np.int32)
    cv2.fillPoly(img3, [pts_mountains], (55, 65, 50))
    # Foreground hills
    pts_fore = np.array([[0, 290], [100, 260], [200, 280], [300, 250], [w, 275], [w, h], [0, h]], np.int32)
    cv2.fillPoly(img3, [pts_fore], (25, 30, 22))
    # Sun
    cv2.circle(img3, (280, 100), 38, (244, 235, 221), -1)

    # Sample 4: Urban Minimalist Skyline
    img4 = np.zeros((h, w, 3), dtype=np.uint8)
    img4[:, :] = (244, 235, 221)  # Warm ivory canvas
    buildings = [
        (30, 120, 60, h), (100, 80, 50, h), (160, 140, 70, h),
        (240, 100, 65, h), (315, 160, 50, h)
    ]
    for bx, by, bw, bh in buildings:
        cv2.rectangle(img4, (bx, by), (bx + bw, bh), (41, 41, 41), -1)
        # Windows
        for wx in range(bx + 8, bx + bw - 8, 14):
            for wy in range(by + 16, bh - 30, 22):
                win_color = (214, 168, 95) if (wx + wy) % 3 == 0 else (232, 117, 54)
                cv2.rectangle(img4, (wx, wy), (wx + 7, wy + 12), win_color, -1)

    # Sample 5: Portrait Abstract Study (Facial proportions, shadows, skin tones)
    img5 = np.zeros((h, w, 3), dtype=np.uint8)
    img5[:, :] = (30, 30, 30)
    # Head contour
    cv2.ellipse(img5, (192, 190), (90, 120), 0, 0, 360, (214, 168, 95), -1)
    # Shadow side
    cv2.ellipse(img5, (180, 190), (75, 115), 0, 90, 270, (180, 130, 70), -1)
    # Eyes
    cv2.ellipse(img5, (155, 170), (18, 10), 0, 0, 360, (244, 235, 221), -1)
    cv2.circle(img5, (155, 170), 6, (23, 23, 23), -1)
    cv2.ellipse(img5, (225, 170), (18, 10), 0, 0, 360, (244, 235, 221), -1)
    cv2.circle(img5, (225, 170), 6, (23, 23, 23), -1)
    # Nose & Lips
    cv2.line(img5, (192, 175), (185, 215), (140, 95, 50), 3)
    cv2.line(img5, (185, 215), (198, 220), (140, 95, 50), 3)
    cv2.ellipse(img5, (192, 245), (28, 9), 0, 0, 360, (190, 75, 45), -1)

    samples = [
        ("sample_architectural_facade.png", img1),
        ("sample_microstructure_mandala.png", img2),
        ("sample_natural_landscape.png", img3),
        ("sample_urban_skyline.png", img4),
        ("sample_portrait_study.png", img5),
    ]

    for fname, arr in samples:
        # Save to dataset/original and samples
        p1 = DATASET_ORIGINAL_DIR / fname
        p2 = SAMPLES_DIR / fname
        cv2.imwrite(str(p1), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(p2), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        print(f"Generated sample: {fname}")

    print("All 5 benchmark sample images successfully created!")


if __name__ == "__main__":
    generate_benchmark_samples()
