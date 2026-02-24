"""Model architecture: MobileNetV2 transfer-learning classifier."""

import tensorflow as tf
from src.config import IMG_SIZE, FINE_TUNE_LAYERS, FINE_TUNE_LR


def build_model():
    """Build and compile a MobileNetV2-based binary classifier.

    Returns:
        tuple: (model, base_model) — compiled Keras model and its base.
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model, base_model


def unfreeze_for_fine_tuning(model, base_model):
    """Unfreeze the last FINE_TUNE_LAYERS of the base model and recompile."""
    base_model.trainable = True
    for layer in base_model.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(FINE_TUNE_LR),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
