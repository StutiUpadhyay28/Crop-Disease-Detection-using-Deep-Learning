"""
Model definitions.

Two routes, selected via `config.BACKBONE`:

  * Transfer learning  (mobilenetv2 / efficientnetb0)
        ImageNet-pretrained backbone -> GlobalAveragePooling -> Dropout ->
        Dense -> Dropout -> Softmax. Trained in two phases (frozen head, then
        fine-tune) by train.py.

  * Custom CNN ("custom")
        A small from-scratch ConvNet. Useful as a baseline to demonstrate the
        accuracy lift transfer learning provides.

Backbone-specific input preprocessing is implemented as a native Keras layer
(NOT a Lambda wrapping an external function), so the saved `.keras` model is
fully self-contained and loads without any `custom_objects`.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

import config


def _preprocessing_layer(backbone):
    """Return a serialisable layer mapping raw [0,255] pixels to the backbone's
    expected input range."""
    if backbone == "mobilenetv2":
        # MobileNetV2 expects inputs in [-1, 1]; this Rescaling reproduces
        # its preprocess_input exactly.
        return layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")
    if backbone == "efficientnetb0":
        # EfficientNet performs its own normalisation internally and expects
        # raw [0, 255] pixels, so preprocessing here is the identity.
        return layers.Lambda(lambda x: x, name="preprocess")
    # Custom CNN: scale to [0, 1].
    return layers.Rescaling(1.0 / 255.0, name="preprocess")


def _build_backbone(backbone):
    shape = (*config.IMG_SIZE, config.CHANNELS)
    if backbone == "mobilenetv2":
        return tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=shape
        )
    if backbone == "efficientnetb0":
        return tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=shape
        )
    raise ValueError(f"Unknown backbone: {backbone!r}")


def _custom_body(x):
    """A compact 4-block CNN: Conv -> BN -> ReLU -> MaxPool, then GAP."""
    for filters in (32, 64, 128, 128):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    return layers.GlobalAveragePooling2D(name="gap")(x)


def build_model(num_classes, backbone=None, augmentation=None,
                dropout=None, dense_units=None):
    """Assemble the full classification model.

    Returns (model, base_model). `base_model` is the pretrained backbone (or
    None for the custom CNN) so train.py can selectively unfreeze it.
    """
    backbone = backbone or config.BACKBONE
    dropout = config.DROPOUT if dropout is None else dropout
    dense_units = config.DENSE_UNITS if dense_units is None else dense_units

    inputs = layers.Input(shape=(*config.IMG_SIZE, config.CHANNELS))
    x = inputs
    if augmentation is not None:
        x = augmentation(x)                     # active only during training
    x = _preprocessing_layer(backbone)(x)

    if backbone == "custom":
        base_model = None
        x = _custom_body(x)
    else:
        base_model = _build_backbone(backbone)
        base_model.trainable = False            # phase 1: frozen
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D(name="gap")(x)

    x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs, outputs, name=f"crop_disease_{backbone}")
    return model, base_model


def unfreeze_top(base_model, fine_tune_at=None):
    """Unfreeze the top of the backbone for fine-tuning.

    BatchNorm layers are kept frozen on purpose: updating their running
    statistics on a small dataset with a tiny learning rate tends to
    destabilise training. This is a standard transfer-learning practice.
    """
    fine_tune_at = config.FINE_TUNE_AT if fine_tune_at is None else fine_tune_at
    base_model.trainable = True
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


if __name__ == "__main__":
    net, base = build_model(num_classes=38)
    net.summary()
    trainable = sum(int(tf.size(w)) for w in net.trainable_weights)
    total = sum(int(tf.size(w)) for w in net.weights)
    print(f"\nTrainable params (frozen-backbone phase): {trainable:,} / {total:,}")
