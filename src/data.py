"""Data loading and preprocessing utilities."""

import tensorflow as tf
import tensorflow_datasets as tfds
from src.config import IMG_SIZE, BATCH_SIZE


def preprocess(image, label):
    """Resize image to IMG_SIZE x IMG_SIZE and normalize to [0, 1]."""
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = image / 255.0
    return image, label


def load_datasets():
    """Load and prepare the cats_vs_dogs training and validation datasets.

    Returns:
        tuple: (train_ds, val_ds) — preprocessed, batched tf.data.Datasets.
    """
    (ds_train_raw, ds_val_raw) = tfds.load(
        "cats_vs_dogs",
        split=["train[:80%]", "train[80%:]"],
        as_supervised=True,
    )

    train_ds = (
        ds_train_raw
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .shuffle(1000)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        ds_val_raw
        .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_ds, val_ds
