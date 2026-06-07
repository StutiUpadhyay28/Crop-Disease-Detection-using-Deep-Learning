"""
Training entry point.

Transfer learning is done in two phases:

  Phase 1 (head):      backbone frozen, train the new classifier head with a
                       normal learning rate. The randomly-initialised head
                       converges without disturbing the pretrained features.

  Phase 2 (fine-tune): unfreeze the top of the backbone and continue training
                       with a much smaller learning rate so the features adapt
                       gently to leaves without catastrophic forgetting.

Regularisation against overfitting: data augmentation + dropout + EarlyStopping
(restore best weights) + ReduceLROnPlateau + balanced class weights.

Run:
    python train.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

import config
import data_loader
import model as model_lib
from augmentation import build_augmentation


def _ensure_dirs():
    for d in (config.MODELS_DIR, config.LOGS_DIR, config.PLOTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _callbacks():
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(config.BEST_CKPT_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=0,
        ),
        tf.keras.callbacks.CSVLogger(
            str(config.LOGS_DIR / "training_log.csv"), append=False
        ),
    ]


def _plot_history(histories, path):
    """Concatenate phase histories and plot accuracy/loss curves."""
    acc, val_acc, loss, val_loss = [], [], [], []
    for h in histories:
        acc += h.history.get("accuracy", [])
        val_acc += h.history.get("val_accuracy", [])
        loss += h.history.get("loss", [])
        val_loss += h.history.get("val_loss", [])

    epochs = range(1, len(acc) + 1)
    boundary = len(histories[0].history.get("accuracy", [])) if histories else 0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(epochs, acc, label="train")
    ax1.plot(epochs, val_acc, label="val")
    ax1.set_title("Accuracy"); ax1.set_xlabel("epoch"); ax1.legend()

    ax2.plot(epochs, loss, label="train")
    ax2.plot(epochs, val_loss, label="val")
    ax2.set_title("Loss"); ax2.set_xlabel("epoch"); ax2.legend()

    if boundary and len(histories) > 1:
        for ax in (ax1, ax2):
            ax.axvline(boundary + 0.5, color="grey", linestyle="--", alpha=0.7)
        ax1.text(boundary + 0.6, ax1.get_ylim()[0], " fine-tune ->", fontsize=8)

    fig.suptitle("Training history")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved training curves -> {path}")


def main():
    tf.random.set_seed(config.SEED)
    _ensure_dirs()

    data = data_loader.load_data()

    augmentation = build_augmentation()
    net, base_model = model_lib.build_model(
        num_classes=data.num_classes, augmentation=augmentation
    )

    # ---- Phase 1: train the head with the backbone frozen -------------------
    net.compile(
        optimizer=tf.keras.optimizers.Adam(config.LR_HEAD),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("\n=== Phase 1: training classifier head (backbone frozen) ===")
    h1 = net.fit(
        data.train_ds,
        validation_data=data.val_ds,
        epochs=config.EPOCHS_HEAD,
        class_weight=data.class_weight,
        callbacks=_callbacks(),
    )
    histories = [h1]

    # ---- Phase 2: fine-tune the top of the backbone -------------------------
    if base_model is not None and config.EPOCHS_FINETUNE > 0:
        print("\n=== Phase 2: fine-tuning top backbone layers ===")
        model_lib.unfreeze_top(base_model)
        net.compile(
            optimizer=tf.keras.optimizers.Adam(config.LR_FINETUNE),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        start = h1.epoch[-1] + 1 if h1.epoch else config.EPOCHS_HEAD
        h2 = net.fit(
            data.train_ds,
            validation_data=data.val_ds,
            epochs=start + config.EPOCHS_FINETUNE,
            initial_epoch=start,
            class_weight=data.class_weight,
            callbacks=_callbacks(),
        )
        histories.append(h2)

    # ---- Persist artifacts --------------------------------------------------
    net.save(config.MODEL_PATH)
    with open(config.CLASS_NAMES_PATH, "w") as f:
        json.dump(data.class_names, f, indent=2)
    _plot_history(histories, config.PLOTS_DIR / "training_history.png")

    print(f"\nSaved model       -> {config.MODEL_PATH}")
    print(f"Saved class names -> {config.CLASS_NAMES_PATH}")
    print("Done. Next: `python evaluate.py` to measure test accuracy.")


if __name__ == "__main__":
    main()
