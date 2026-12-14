"""
CLI Entrypoint for RESTORE AI Training Pipeline
Redirects to models/train_model.py
"""

import argparse
from models.train_model import run_training_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RESTORE AI Training Pipeline")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--samples_per_image", type=int, default=6, help="Variations per clean image")
    parser.add_argument("--max_images", type=int, default=None, help="Optional cap on source images")
    args = parser.parse_args()

    run_training_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        samples_per_image=args.samples_per_image,
        max_images=args.max_images
    )
