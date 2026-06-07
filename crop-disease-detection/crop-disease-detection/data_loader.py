"""
Dataset loading and splitting.

Why build file lists by hand instead of `image_dataset_from_directory`?
  1. We get a *stratified, deterministic* train/val/test split (no class drift,
     fully reproducible from SEED).
  2. The test set is carved out once and never touched during training or
     hyperparameter tuning — so the "accuracy on unseen images" number is honest.
  3. We can optionally subsample per class or collapse to a binary problem.

Images are returned as raw float32 tensors in [0, 255]. Backbone-specific
preprocessing is baked into the model (see model.py), so the same raw pipeline
works for training, evaluation, and OpenCV inference without surprises.
"""

import random
from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import config

AUTOTUNE = tf.data.AUTOTUNE
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass
class Dataset:
    train_ds: tf.data.Dataset
    val_ds: tf.data.Dataset
    test_ds: tf.data.Dataset
    class_names: list
    class_weight: dict
    num_classes: int
    counts: dict  # {"train": n, "val": n, "test": n}


def _gather_filepaths():
    """Walk the data directory and return (filepaths, labels, class_names)."""
    data_dir = config.DATA_DIR
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_dir}'.\n"
            "Download PlantVillage first:  python download_data.py  "
            "(see README for details)."
        )

    class_dirs = sorted(d for d in data_dir.iterdir() if d.is_dir())
    if not class_dirs:
        raise RuntimeError(f"No class sub-folders found inside '{data_dir}'.")

    filepaths, labels, class_names = [], [], []
    rng = random.Random(config.SEED)

    for idx, cdir in enumerate(class_dirs):
        images = [p for p in cdir.rglob("*") if p.suffix.lower() in _IMAGE_EXTS]
        if config.SUBSET_PER_CLASS:
            rng.shuffle(images)
            images = images[: config.SUBSET_PER_CLASS]
        class_names.append(cdir.name)
        for p in images:
            filepaths.append(str(p))
            labels.append(idx)

    return filepaths, labels, class_names


def _binarize(labels, class_names):
    """Collapse multi-class labels into {0: healthy, 1: diseased}."""
    healthy = [i for i, name in enumerate(class_names) if "healthy" in name.lower()]
    healthy_set = set(healthy)
    new_labels = [0 if lbl in healthy_set else 1 for lbl in labels]
    return new_labels, ["healthy", "diseased"]


def _decode(path, label):
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=config.CHANNELS, expand_animations=False)
    img = tf.image.resize(img, config.IMG_SIZE)
    img = tf.cast(img, tf.float32)
    return img, label


def _make_ds(paths, labels, training):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=config.SEED, reshuffle_each_iteration=True)
    ds = ds.map(_decode, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(config.BATCH_SIZE).prefetch(AUTOTUNE)
    return ds


def load_data(verbose=True):
    """Return a `Dataset` bundle with deterministic, stratified splits."""
    filepaths, labels, class_names = _gather_filepaths()

    if config.BINARY:
        labels, class_names = _binarize(labels, class_names)

    labels = np.asarray(labels)

    # Stratified split: first peel off the test set, then split the rest.
    x_tmp, x_test, y_tmp, y_test = train_test_split(
        filepaths, labels,
        test_size=config.TEST_SPLIT,
        stratify=labels,
        random_state=config.SEED,
    )
    val_relative = config.VAL_SPLIT / (1.0 - config.TEST_SPLIT)
    x_train, x_val, y_train, y_val = train_test_split(
        x_tmp, y_tmp,
        test_size=val_relative,
        stratify=y_tmp,
        random_state=config.SEED,
    )

    # Balanced class weights computed ONLY from the training split.
    present = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=present, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(present, weights)}

    train_ds = _make_ds(x_train, y_train, training=True)
    val_ds = _make_ds(x_val, y_val, training=False)
    test_ds = _make_ds(x_test, y_test, training=False)  # never shuffled

    counts = {"train": len(x_train), "val": len(x_val), "test": len(x_test)}

    if verbose:
        print(f"Classes ({len(class_names)}): {class_names}")
        print(f"Split -> train: {counts['train']} | "
              f"val: {counts['val']} | test: {counts['test']}")

    return Dataset(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        class_names=class_names,
        class_weight=class_weight,
        num_classes=len(class_names),
        counts=counts,
    )


if __name__ == "__main__":
    # Quick smoke test: prints split sizes and one batch shape.
    data = load_data()
    images, labels = next(iter(data.train_ds))
    print(f"Batch images: {images.shape}, dtype={images.dtype}")
    print(f"Batch labels: {labels.shape}")
    print(f"Class weights: {data.class_weight}")
