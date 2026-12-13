"""Turns raw sensor / landmark data into model-ready features."""
import json
import os
import numpy as np
from config import SEQ_LEN, CALIB_PATH


def landmarks_to_features(lm):
    """lm: (21, 3) hand landmarks (MediaPipe-style, image coordinates).

    Returns a 66-vector for ONE hand:
      - 63 values: landmarks relative to the wrist, scaled by hand size
        (so the result does not depend on how far the hand is from the camera)
      - 3 values: absolute wrist position (captures hand movement)
    """
    lm = np.asarray(lm, dtype=np.float32).reshape(21, 3)
    wrist = lm[0].copy()
    rel = lm - wrist
    scale = float(np.linalg.norm(rel, axis=1).max())
    if scale < 1e-6:
        scale = 1.0
    rel = rel / scale
    return np.concatenate([rel.ravel(), wrist]).astype(np.float32)


def hands_to_features(hands):
    """hands: list of 0, 1 or 2 arrays of shape (21, 3).

    Returns a 132-vector (two slots of 66). Hands are ordered left-to-right in the
    image, so the slot order stays stable. If only one hand is visible, the second
    slot is zeros.
    """
    hands = sorted([np.asarray(h, dtype=np.float32).reshape(21, 3) for h in hands],
                   key=lambda h: h[0][0])[:2]
    parts = [landmarks_to_features(h) for h in hands]
    while len(parts) < 2:
        parts.append(np.zeros(66, dtype=np.float32))
    return np.concatenate(parts).astype(np.float32)


def resample(seq, length=SEQ_LEN):
    """Linearly resample a (T, D) sequence to (length, D)."""
    seq = np.asarray(seq, dtype=np.float32)
    if len(seq) == 0:
        return np.zeros((length, 0), dtype=np.float32)
    if len(seq) == 1:
        return np.repeat(seq, length, axis=0)
    old = np.linspace(0, 1, len(seq))
    new = np.linspace(0, 1, length)
    return np.stack([np.interp(new, old, seq[:, d]) for d in range(seq.shape[1])],
                    axis=1).astype(np.float32)


def resample_with_gaps(seq, present, length=SEQ_LEN):
    """Resample a camera sequence that may contain frames with no hand detected.

    seq: (T, D) with zeros where the hand was missing; present: (T,) bool.
    Missing frames stay zero so the model can learn to cope with them.
    """
    seq = np.asarray(seq, dtype=np.float32)
    present = np.asarray(present, dtype=bool)
    idx = np.linspace(0, len(seq) - 1, length).round().astype(int)
    out = seq[idx].copy()
    out[~present[idx]] = 0.0
    return out


class GloveCalibrator:
    """Converts raw glove readings to a standard range.

    Flex sensors: raw value -> 0 (open hand) .. 1 (closed fist), using a short
    calibration. IMU: accelerometer in g, gyroscope scaled by 1/250.
    """

    def __init__(self, open_vals=None, fist_vals=None):
        self.open = None if open_vals is None else np.asarray(open_vals, dtype=np.float32)
        self.fist = None if fist_vals is None else np.asarray(fist_vals, dtype=np.float32)

    def fit(self, open_samples, fist_samples):
        self.open = np.mean(np.asarray(open_samples)[:, :5], axis=0)
        self.fist = np.mean(np.asarray(fist_samples)[:, :5], axis=0)

    def apply(self, raw):
        raw = np.asarray(raw, dtype=np.float32).copy()
        if self.open is not None and self.fist is not None:
            span = np.where(np.abs(self.fist - self.open) < 1e-3, 1.0, self.fist - self.open)
            raw[:5] = np.clip((raw[:5] - self.open) / span, 0.0, 1.0)
        raw[8:11] = raw[8:11] / 250.0
        return raw

    def save(self, path=CALIB_PATH):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"open": self.open.tolist(), "fist": self.fist.tolist()}, f)

    @classmethod
    def load(cls, path=CALIB_PATH):
        if not os.path.exists(path):
            return cls()
        with open(path) as f:
            d = json.load(f)
        return cls(d["open"], d["fist"])
