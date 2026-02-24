"""Training pipeline: feature extraction + fine-tuning."""

import matplotlib.pyplot as plt

from src.config import FEATURE_EXTRACTION_EPOCHS, FINE_TUNE_EPOCHS, MODEL_SAVE_PATH
from src.data import load_datasets
from src.model import build_model, unfreeze_for_fine_tuning


def plot_history(history, title_prefix=""):
    """Plot accuracy and loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history["accuracy"], label="Train")
    ax1.plot(history.history["val_accuracy"], label="Validation")
    ax1.set_title(f"{title_prefix} Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(history.history["loss"], label="Train")
    ax2.plot(history.history["val_loss"], label="Validation")
    ax2.set_title(f"{title_prefix} Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(f"{title_prefix.lower().replace(' ', '_')}_curves.png", dpi=150)
    plt.show()


def train():
    """Full training pipeline: feature extraction → fine-tuning → save."""
    print("Loading datasets...")
    train_ds, val_ds = load_datasets()

    # Phase 1 — Feature extraction
    print("\n=== Phase 1: Feature Extraction ===")
    model, base_model = build_model()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FEATURE_EXTRACTION_EPOCHS,
    )
    plot_history(history, title_prefix="Feature Extraction")

    # Phase 2 — Fine-tuning
    print("\n=== Phase 2: Fine-Tuning ===")
    model = unfreeze_for_fine_tuning(model, base_model)
    history_fine = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FINE_TUNE_EPOCHS,
    )
    plot_history(history_fine, title_prefix="Fine-Tuning")

    # Evaluate
    print("\n=== Evaluation ===")
    loss, acc = model.evaluate(val_ds)
    print(f"Validation Loss: {loss:.4f} — Validation Accuracy: {acc:.4f}")

    # Save
    model.save(MODEL_SAVE_PATH)
    print(f"\nModel saved to {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    train()
