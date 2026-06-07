"""
Evaluate a trained model on the held-out test set.

Because data_loader builds splits deterministically from `config.SEED`, the test
set reconstructed here is the *exact* set that was never seen during training or
tuning — so the reported accuracy is a fair estimate of generalisation.

Outputs:
  * overall test accuracy + loss
  * per-class precision / recall / F1 (sklearn classification report)
  * a confusion-matrix heatmap saved to artifacts/plots/

Run:
    python evaluate.py
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

import config
import data_loader


def _load_class_names(fallback):
    if config.CLASS_NAMES_PATH.exists():
        with open(config.CLASS_NAMES_PATH) as f:
            return json.load(f)
    return fallback


def _plot_confusion(cm, class_names, path, normalize=True):
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True).clip(min=1)

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.5), max(5, n * 0.5)))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else cm.max())
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix" + (" (normalised)" if normalize else ""))

    # Annotate only when the grid is small enough to stay readable.
    if n <= 12:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        fontsize=8, color="black")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved confusion matrix -> {path}")


def main():
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at '{config.MODEL_PATH}'. Run `python train.py` first."
        )

    data = data_loader.load_data(verbose=False)
    class_names = _load_class_names(data.class_names)

    print(f"Loading model from {config.MODEL_PATH} ...")
    net = tf.keras.models.load_model(config.MODEL_PATH)

    loss, acc = net.evaluate(data.test_ds, verbose=0)
    print(f"\nTest set: {data.counts['test']} images")
    print(f"Test accuracy: {acc:.4f}")
    print(f"Test loss:     {loss:.4f}\n")

    # Order is preserved because test_ds is not shuffled.
    y_true = np.concatenate([y.numpy() for _, y in data.test_ds])
    probs = net.predict(data.test_ds, verbose=0)
    y_pred = probs.argmax(axis=1)

    print("Classification report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    _plot_confusion(cm, class_names, config.PLOTS_DIR / "confusion_matrix.png")


if __name__ == "__main__":
    main()
