# Crop Disease Detection using Computer Vision

A CNN that classifies crop leaves as healthy or diseased from images. Built with
**TensorFlow/Keras**, **OpenCV**, and **scikit-learn**, with transfer learning,
image augmentation, and proper hyperparameter tuning. Trained and evaluated on
the **PlantVillage** dataset (~54k images, 38 classes).

This repo is **end-to-end**: dataset download → stratified splitting →
augmentation → transfer-learning model → two-phase training → honest evaluation
on a held-out test set → an OpenCV inference pipeline → an optional demo app.

---

## Features

- **Transfer learning** with an ImageNet-pretrained backbone (MobileNetV2 by
  default; EfficientNetB0 and a from-scratch custom CNN are drop-in options).
- **Two-phase training** — train the head with the backbone frozen, then
  fine-tune the top layers at a low learning rate.
- **Image augmentation** baked into the model graph (flips, rotation, zoom,
  translation, contrast) — active only at train time.
- **Real hyperparameter tuning** via KerasTuner Hyperband (dropout, dense width,
  learning rate).
- **Honest evaluation** — a stratified, deterministic test set that's never seen
  during training or tuning, plus a full classification report and confusion
  matrix.
- **OpenCV + TensorFlow inference pipeline** with single-image, batch, and
  annotated-output modes, plus a Streamlit demo.

---

## Project structure

```
crop-disease-detection/
├── config.py           # All hyperparameters and paths
├── data_loader.py      # Stratified train/val/test split + tf.data pipeline
├── augmentation.py     # Keras augmentation layers
├── model.py            # Custom CNN + transfer-learning backbones
├── train.py            # Two-phase training with callbacks
├── tune.py             # KerasTuner Hyperband hyperparameter search
├── evaluate.py         # Test-set metrics + confusion matrix
├── inference.py        # OpenCV + TF inference pipeline (CLI)
├── app.py              # Optional Streamlit demo
├── download_data.py    # PlantVillage download helper
├── requirements.txt
└── README.md
```

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset

```bash
python download_data.py        # needs a Kaggle API token — see the file header
```

Expected layout (the Kaggle PlantVillage upload already matches this):

```
data/PlantVillage/<ClassName>/<image>.jpg
```

Sanity-check the split:

```bash
python data_loader.py
```

---

## Usage

```bash
# 1. (Optional) Search for good head hyperparameters
python tune.py            # writes artifacts/tuner/best_hyperparameters.json

#    -> copy the values into config.py (DROPOUT, DENSE_UNITS, LR_HEAD)

# 2. Train (two-phase: frozen head, then fine-tune)
python train.py           # saves artifacts/models/crop_disease_model.keras

# 3. Evaluate on the held-out test set
python evaluate.py        # prints accuracy + classification report,
                          # saves artifacts/plots/confusion_matrix.png

# 4. Run inference on new images
python inference.py --image path/to/leaf.jpg
python inference.py --image leaf.jpg --annotate --output prediction.jpg
python inference.py --dir path/to/folder

# 5. (Optional) Interactive demo
streamlit run app.py
```

---

## Configuration

Everything tunable lives in `config.py`. The most useful knobs:

| Setting             | What it does                                                        |
|---------------------|---------------------------------------------------------------------|
| `BACKBONE`          | `"mobilenetv2"`, `"efficientnetb0"`, or `"custom"`                  |
| `BINARY`            | `True` collapses all classes to `{healthy, diseased}`               |
| `SUBSET_PER_CLASS`  | Cap images per class (e.g. `135` → ~5,100 images total)             |
| `EPOCHS_HEAD` / `EPOCHS_FINETUNE` | Length of each training phase                         |
| `FINE_TUNE_AT`      | How many backbone layers to keep frozen during fine-tuning          |

**To reproduce a "5,000+ images" run:** set `SUBSET_PER_CLASS = 135`. With 38
classes that's ~5,100 labelled images.

---

## Results (expected)

On full PlantVillage with MobileNetV2 transfer learning + fine-tuning, test
accuracy typically lands in the **mid-90s%** — comfortably above the 90% target,
even on a ~5k-image subset. `evaluate.py` reports the exact number on your run
along with per-class precision/recall/F1 and a confusion matrix. Numbers vary
with the dataset size, subset, and hardware.

---

## Key design decisions (and how to talk about them)

- **No data leakage.** The test set is carved out once with a fixed seed and
  stratification, and it's reconstructed identically in `evaluate.py`. It's never
  used for training or tuning, so the reported accuracy is a fair generalisation
  estimate — not a number inflated by peeking.
- **Three independent regularisers** fight overfitting: augmentation, dropout,
  and EarlyStopping with best-weight restore (plus `ReduceLROnPlateau` and
  balanced class weights for imbalance).
- **Two-phase fine-tuning.** Training a random head on top of frozen pretrained
  features first, *then* unfreezing the backbone at a tiny learning rate, avoids
  large gradients destroying the pretrained representation early on.
- **BatchNorm stays frozen during fine-tuning** — updating its running
  statistics on a small dataset with a low LR tends to destabilise training.
- **Preprocessing is inside the model.** Backbone-specific normalisation is a
  native Keras layer, so the saved model is self-contained and the OpenCV
  inference path can feed raw resized pixels with zero risk of train/serve skew.
- **Why OpenCV in an inference pipeline?** It mirrors deployment: images come
  from files or a camera, OpenCV handles I/O, colour conversion (BGR→RGB), and
  resizing, then draws the prediction back onto the frame.

---

## Notes & limitations

- PlantVillage images are mostly single leaves on uniform backgrounds, so
  in-the-wild field photos (clutter, multiple leaves, varied lighting) will be
  harder. Collecting field data or adding stronger augmentation closes part of
  that gap.
- Training time depends heavily on hardware; a GPU is strongly recommended for
  the full dataset.
