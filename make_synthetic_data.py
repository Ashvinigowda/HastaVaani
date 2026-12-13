"""Creates data/dataset.npz from simulated data (no hardware needed)."""
import argparse
import os
import numpy as np
from synthetic import build_dataset
from config import DATASET_PATH, CLASSES_FILE

ap = argparse.ArgumentParser()
ap.add_argument("--signers", type=int, default=12)
ap.add_argument("--reps", type=int, default=25)
a = ap.parse_args()

if os.path.exists(CLASSES_FILE):
    os.remove(CLASSES_FILE)
    print('Removed data/classes.json (synthetic data uses the default 11 signs).')
G, C, Y, S = build_dataset(a.signers, a.reps)
os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
np.savez_compressed(DATASET_PATH, glove=G, cam=C, y=Y, signer=S)
print(f"Saved {len(Y)} samples from {a.signers} simulated signers -> {DATASET_PATH}")
print("glove", G.shape, "camera", C.shape)
