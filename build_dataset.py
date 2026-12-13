"""Merges everything in data/raw into data/dataset.npz (ready for train.py)."""
import glob
import numpy as np
from config import RAW_DIR, DATASET_PATH

files = sorted(glob.glob(f"{RAW_DIR}/*.npz"))
if not files:
    raise SystemExit("No recordings found in data/raw. Run record.py first.")
G, C, Y, names = [], [], [], []
for f in files:
    d = np.load(f, allow_pickle=True)
    G.append(d["glove"]); C.append(d["cam"]); Y.append(int(d["y"])); names.append(str(d["signer"]))
ids = {n: i for i, n in enumerate(sorted(set(names)))}
S = np.array([ids[n] for n in names], dtype=np.int64)
np.savez_compressed(DATASET_PATH, glove=np.stack(G), cam=np.stack(C), y=np.array(Y, dtype=np.int64), signer=S)
print(f"{len(files)} samples, {len(ids)} signers -> {DATASET_PATH}")
print("signers:", ids)
if len(ids) < 4:
    print("Tip: use --test-signers 1 when training with only a few signers.")
