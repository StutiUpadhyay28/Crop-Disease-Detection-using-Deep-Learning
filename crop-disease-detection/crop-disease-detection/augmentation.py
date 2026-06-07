"""
Image augmentation.

Implemented as Keras preprocessing layers so the pipeline can be baked directly
into the model graph. These layers are active ONLY during `model.fit(...)` and
become no-ops at inference time automatically — so we never accidentally augment
images we're trying to classify.

Augmentation is one of three regularisers in this project (the others being
dropout and early stopping). On a leaf-classification task, flips / rotations /
zooms are label-preserving and cheap robustness wins.
"""

from tensorflow.keras import layers, Sequential


def build_augmentation():
    return Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.20),      # +/- ~72 degrees
            layers.RandomZoom(0.15),
            layers.RandomTranslation(0.10, 0.10),
            layers.RandomContrast(0.15),
        ],
        name="augmentation",
    )
