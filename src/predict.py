"""Predict on a single image using the fine-tuned CNN."""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing import image

from src.config import IMG_SIZE, MODEL_SAVE_PATH


def predict_image(img_path, model=None):
    """Run prediction on a single image.

    Args:
        img_path: Path to the image file.
        model: Pre-loaded Keras model (loads from disk if None).

    Returns:
        tuple: (label, confidence)
    """
    if model is None:
        model = tf.keras.models.load_model(MODEL_SAVE_PATH)

    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)[0][0]

    if prediction > 0.5:
        label, confidence = "DOG", prediction
    else:
        label, confidence = "CAT", 1 - prediction

    return label, confidence


def main():
    parser = argparse.ArgumentParser(description="Predict cat or dog from an image.")
    parser.add_argument("image", help="Path to the image file.")
    parser.add_argument("--model", default=MODEL_SAVE_PATH, help="Path to the .h5 model file.")
    args = parser.parse_args()

    model = tf.keras.models.load_model(args.model)
    label, confidence = predict_image(args.image, model=model)

    img = image.load_img(args.image)
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"{label} ({confidence * 100:.2f}%)")
    plt.show()

    print(f"Prediction: {label}")
    print(f"Confidence: {confidence * 100:.2f}%")


if __name__ == "__main__":
    main()
