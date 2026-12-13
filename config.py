"""Shared settings for the HastaVaani prototype."""

import json
import os

# Default vocabulary. Class 0 should stay "idle" (resting hand, no sign) for live use.
DEFAULT_SIGNS = ["idle", "hello", "thank_you", "help", "pain", "water",
                 "doctor", "medicine", "yes", "no", "fever"]

# If you imported a Kaggle dataset, import_kaggle.py writes its class names here and the
# whole project switches to them automatically. Delete data/classes.json to go back.
CLASSES_FILE = "data/classes.json"
if os.path.exists(CLASSES_FILE):
    with open(CLASSES_FILE) as _f:
        SIGNS = json.load(_f)
else:
    SIGNS = list(DEFAULT_SIGNS)

# Text that is shown and spoken for each sign
SIGN_TEXT = {
    "idle": "", "hello": "Hello", "thank_you": "Thank you", "help": "Help",
    "pain": "Pain", "water": "Water", "doctor": "Doctor", "medicine": "Medicine",
    "yes": "Yes", "no": "No", "fever": "Fever",
}
for _s in SIGNS:
    SIGN_TEXT.setdefault(_s, _s.replace("_", " ").title())

SEQ_LEN = 30          # every sign is resampled to 30 time steps
WINDOW_SEC = 1.5      # length of one sign recording / live window
GLOVE_DIM = 11        # 5 flex + 3 accelerometer + 3 gyroscope
HAND_DIM = 66         # one hand: 21 landmarks x 3 (wrist-relative) + wrist position (3)
CAM_DIM = 132         # two hand slots (ISL uses both hands); an unused slot is all zeros

DATA_DIR = "data"
MODEL_DIR = "models"
RAW_DIR = "data/raw"
DATASET_PATH = "data/dataset.npz"
CALIB_PATH = "data/glove_calib.json"
