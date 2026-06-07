"""
Hyperparameter tuning with KerasTuner (Hyperband).

Searches over the classifier-head hyperparameters that most affect
generalisation: dropout rate, dense-layer width, and learning rate. Hyperband
allocates more epochs to promising configs and prunes the rest, so the search
is far cheaper than a full grid.

The backbone stays frozen during the search (we're tuning the head); once the
best config is found, plug those values into config.py and run the full
two-phase `train.py` to fine-tune.

Run:
    python tune.py
"""

import json

import keras_tuner as kt
import tensorflow as tf

import config
import data_loader
import model as model_lib
from augmentation import build_augmentation

# Populated in main() so the build function can see how many classes exist.
_NUM_CLASSES = None


def build_tunable(hp):
    dropout = hp.Float("dropout", 0.2, 0.5, step=0.1)
    dense_units = hp.Choice("dense_units", [64, 128, 256])
    lr = hp.Choice("learning_rate", [1e-3, 5e-4, 1e-4])

    net, _ = model_lib.build_model(
        num_classes=_NUM_CLASSES,
        augmentation=build_augmentation(),
        dropout=dropout,
        dense_units=dense_units,
    )
    net.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return net


def main():
    global _NUM_CLASSES
    tf.random.set_seed(config.SEED)

    data = data_loader.load_data()
    _NUM_CLASSES = data.num_classes

    tuner = kt.Hyperband(
        build_tunable,
        objective="val_accuracy",
        max_epochs=config.EPOCHS_HEAD,
        factor=3,
        directory=str(config.TUNER_DIR),
        project_name="crop_disease",
        seed=config.SEED,
        overwrite=True,
    )

    stop_early = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )

    print("Starting hyperparameter search ...")
    tuner.search(
        data.train_ds,
        validation_data=data.val_ds,
        epochs=config.EPOCHS_HEAD,
        class_weight=data.class_weight,
        callbacks=[stop_early],
    )

    best_hp = tuner.get_best_hyperparameters(num_trials=1)[0]
    print("\nBest hyperparameters found:")
    best = {
        "dropout": best_hp.get("dropout"),
        "dense_units": best_hp.get("dense_units"),
        "learning_rate": best_hp.get("learning_rate"),
    }
    for k, v in best.items():
        print(f"  {k}: {v}")

    config.TUNER_DIR.mkdir(parents=True, exist_ok=True)
    out = config.TUNER_DIR / "best_hyperparameters.json"
    with open(out, "w") as f:
        json.dump(best, f, indent=2)
    print(f"\nSaved -> {out}")
    print("Copy these into config.py (DROPOUT, DENSE_UNITS, LR_HEAD), "
          "then run `python train.py`.")


if __name__ == "__main__":
    main()
