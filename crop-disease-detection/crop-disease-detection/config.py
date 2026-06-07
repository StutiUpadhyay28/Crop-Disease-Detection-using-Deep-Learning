"""
Central configuration for the Crop Disease Detection project.

Every tunable knob lives here so experiments are reproducible and the rest of
the codebase stays free of magic numbers. Edit this file (or override at the
top of a script) rather than scattering constants across modules.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent

# Expected dataset layout (PlantVillage from Kaggle):
#   data/PlantVillage/<ClassName>/<image>.jpg
DATA_DIR = PROJECT_ROOT / "data" / "PlantVillage"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
LOGS_DIR = ARTIFACTS_DIR / "logs"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
TUNER_DIR = ARTIFACTS_DIR / "tuner"

MODEL_PATH = MODELS_DIR / "crop_disease_model.keras"
BEST_CKPT_PATH = MODELS_DIR / "best_model.keras"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
IMG_SIZE = (224, 224)          # (height, width) — 224 is MobileNetV2 / EfficientNetB0 native
CHANNELS = 3
BATCH_SIZE = 32
SEED = 42

VAL_SPLIT = 0.15               # fraction of ALL data used for validation
TEST_SPLIT = 0.15              # fraction of ALL data held out, never seen in training/tuning

# Cap images per class. Set to an int to subsample a large dataset.
# PlantVillage has 38 classes; SUBSET_PER_CLASS=135 -> ~5,130 images (matches a
# "5,000+ labeled images" project scope). Leave None to use the full dataset.
SUBSET_PER_CLASS = None

# If True, collapse all classes into a binary {healthy, diseased} problem.
# (A class is "healthy" iff the folder name contains the word "healthy".)
BINARY = False

# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
# "mobilenetv2"  -> fast, lightweight, great for real-time / edge inference
# "efficientnetb0" -> slightly higher accuracy, a bit heavier
# "custom"       -> a small CNN trained from scratch (baseline / ablation)
BACKBONE = "mobilenetv2"

DROPOUT = 0.3
DENSE_UNITS = 128

# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
EPOCHS_HEAD = 15               # phase 1: backbone frozen, train only the new head
EPOCHS_FINETUNE = 10           # phase 2: unfreeze top of backbone and fine-tune
LR_HEAD = 1e-3
LR_FINETUNE = 1e-5             # much smaller LR so we don't wreck pretrained weights
FINE_TUNE_AT = 100             # unfreeze backbone layers from this index onward
EARLY_STOPPING_PATIENCE = 5

# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
CONFIDENCE_THRESHOLD = 0.50    # below this, the prediction is flagged "uncertain"
