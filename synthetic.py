"""Synthetic glove + camera data, so the whole pipeline runs WITHOUT hardware.

IMPORTANT: this is simulated data. Accuracy on it only proves that the code works.
For your report, record real data (see record.py) and train on that.

Each sign has a finger-bend profile (start -> end) and a hand-motion pattern.
Signs in the same "family" share finger shapes and differ mainly in motion, so
one stream alone is not enough, which is what fusion is meant to fix.
"""
import numpy as np
from config import DEFAULT_SIGNS as SIGNS, SEQ_LEN, GLOVE_DIM, CAM_DIM
from features import landmarks_to_features

N = len(SIGNS)
# families: signs that share a hand shape
FAMILIES = [[0], [1, 2], [3, 6], [4, 10], [5, 7], [8, 9]]


def _class_params(seed=7):
    rng = np.random.default_rng(seed)
    params = {}
    for fam in FAMILIES:
        start = rng.uniform(0.0, 1.0, 5)
        end = rng.uniform(0.0, 1.0, 5)
        for c in fam:
            d = rng.normal(size=3)
            params[c] = dict(
                start=np.clip(start + rng.normal(0, 0.03, 5), 0, 1),
                end=np.clip(end + rng.normal(0, 0.03, 5), 0, 1),
                dir=d / np.linalg.norm(d),
                amp=rng.uniform(0.6, 1.0),
                freq=rng.uniform(0.7, 2.2),
                phase=rng.uniform(0, 2 * np.pi),
                gdir=rng.normal(size=3),
            )
    # idle = relaxed open hand, no motion
    params[0].update(start=np.zeros(5), end=np.zeros(5), amp=0.0)
    return params


PARAMS = _class_params()


def new_signer(rng):
    """Each signer has their own sensor offsets, speed and noise."""
    return dict(
        gain=rng.uniform(0.85, 1.15, 5),
        offset=rng.normal(0, 0.10, 5),
        speed=rng.uniform(0.8, 1.25),
        cam_noise=rng.uniform(0.03, 0.07),
        imu_noise=rng.uniform(0.5, 1.0),
        drop=rng.uniform(0.05, 0.25),   # chance a camera frame has no hand
    )


def _hand_points(bend):
    """Very simple 21-point hand: wrist + 5 fingers x (MCP, PIP, DIP, TIP)."""
    pts = [np.zeros(3)]
    for f in range(5):
        base = np.array([(f - 2) * 0.18, 0.55, 0.0])
        pos = base.copy()
        pts.append(pos.copy())
        angle = 0.0
        for _ in range(3):
            angle += bend[f] * 0.95
            pos = pos + 0.17 * np.array([0.0, np.cos(angle), np.sin(angle)])
            pts.append(pos.copy())
    return np.array(pts)


def generate_sample(cls, signer, rng, T=SEQ_LEN):
    """Returns glove (T, 11) and camera (T, 66) for one repetition of sign `cls`."""
    p = PARAMS[cls]
    t = np.linspace(0, 1, T)
    delay = rng.uniform(0.0, 0.15)
    tw = np.clip((t - delay) * signer["speed"], 0, 1)
    smooth = tw * tw * (3 - 2 * tw)
    bend = p["start"][None] + (p["end"] - p["start"])[None] * smooth[:, None]   # (T, 5)

    phase = p["phase"] + rng.normal(0, 0.3)
    wave = 2 * np.pi * p["freq"] * tw + phase
    pos = p["amp"] * np.sin(wave)[:, None] * p["dir"][None]                       # (T, 3)
    vel = np.gradient(pos, axis=0) * T
    acc = np.gradient(vel, axis=0) * 0.08
    gyro = p["amp"] * np.cos(wave)[:, None] * p["gdir"][None] * 0.5

    # --- glove (already in calibrated units) ---
    flex = np.clip(bend * signer["gain"] + signer["offset"] + rng.normal(0, 0.09, bend.shape), 0, 1)
    acc_g = acc + rng.normal(0, signer["imu_noise"], acc.shape)
    gyro_g = gyro + rng.normal(0, signer["imu_noise"], gyro.shape)
    glove = np.concatenate([flex, acc_g, gyro_g], axis=1).astype(np.float32)

    # --- camera ---
    cam = np.zeros((T, CAM_DIM), dtype=np.float32)
    for i in range(T):
        if rng.random() < signer["drop"]:
            continue  # hand not detected in this frame
        pts = _hand_points(np.clip(bend[i] + rng.normal(0, 0.12, 5), 0, 1))
        pts = pts + np.array([0.5, 0.5, 0.0]) + 0.03 * pos[i]
        pts = pts + rng.normal(0, signer["cam_noise"], pts.shape)
        cam[i, :66] = landmarks_to_features(pts)
    return glove, cam


def build_dataset(n_signers=12, reps=25, seed=0):
    rng = np.random.default_rng(seed)
    G, C, Y, S = [], [], [], []
    for s in range(n_signers):
        signer = new_signer(rng)
        for cls in range(N):
            for _ in range(reps):
                g, c = generate_sample(cls, signer, rng)
                G.append(g); C.append(c); Y.append(cls); S.append(s)
    return (np.stack(G), np.stack(C), np.array(Y, dtype=np.int64), np.array(S, dtype=np.int64))
