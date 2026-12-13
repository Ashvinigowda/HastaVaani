"""Record your own sign samples with the webcam (and the glove, if you have one).

Examples
  python record.py --signer alice --glove none            # camera only, no hardware
  python record.py --signer alice --glove sim             # camera real, glove simulated (testing only)
  python record.py --signer alice --glove serial --port COM3

Controls: it counts down, records 1.5 s, and moves on.  q = quit, s = skip this sign.
"""
import argparse
import os
import time
import cv2
import numpy as np
from config import SIGNS, SEQ_LEN, WINDOW_SEC, RAW_DIR, GLOVE_DIM, CAM_DIM
from camera import HandTracker
from features import resample, resample_with_gaps
from glove_io import make_glove

ap = argparse.ArgumentParser()
ap.add_argument("--signer", required=True, help="a name or id, e.g. alice")
ap.add_argument("--glove", default="none", choices=["none", "sim", "serial"])
ap.add_argument("--port", default=None)
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--signs", nargs="*", default=SIGNS)
ap.add_argument("--camera", type=int, default=0)
a = ap.parse_args()

os.makedirs(RAW_DIR, exist_ok=True)
cap = cv2.VideoCapture(a.camera)
tracker = HandTracker()
glove = make_glove(a.glove, a.port)
glove.start()


def show(frame, text, color=(255, 255, 255), line2=""):
    cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    if line2:
        cv2.putText(frame, line2, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow("HastaVaani - record", frame)
    return cv2.waitKey(1) & 0xFF


def next_index(signer, sign):
    n = 0
    while os.path.exists(f"{RAW_DIR}/{signer}_{sign}_{n:03d}.npz"):
        n += 1
    return n


quit_all = False
for sign in a.signs:
    if quit_all:
        break
    label = SIGNS.index(sign)
    rep = 0
    while rep < a.reps and not quit_all:
        # countdown
        t0 = time.time()
        while time.time() - t0 < 2.0:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            _, res = tracker.process(frame)
            tracker.draw(frame, res)
            key = show(frame, f"Get ready: {sign.upper()}  ({rep + 1}/{a.reps})", (0, 255, 255),
                       "q = quit, s = skip sign")
            if key == ord("q"): quit_all = True; break
            if key == ord("s"): rep = a.reps; break
        if quit_all or rep >= a.reps:
            break
        # record
        glove.set_sign(label)
        cam_f, present, glove_f = [], [], []
        t0 = time.time()
        while time.time() - t0 < WINDOW_SEC:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            feat, res = tracker.process(frame)
            tracker.draw(frame, res)
            cam_f.append(feat if feat is not None else np.zeros(CAM_DIM, np.float32))
            present.append(feat is not None)
            glove_f.append(glove.latest())
            show(frame, f"RECORDING: {sign.upper()}", (0, 0, 255))
        if sum(present) < 0.6 * len(present):
            print(f"  hand visible in too few frames, repeat ({sign} {rep + 1})")
            continue
        cam = resample_with_gaps(np.array(cam_f), np.array(present), SEQ_LEN)
        gl = resample(np.array(glove_f), SEQ_LEN) if a.glove != "none" else np.zeros((SEQ_LEN, GLOVE_DIM), np.float32)
        idx = next_index(a.signer, sign)
        np.savez(f"{RAW_DIR}/{a.signer}_{sign}_{idx:03d}.npz", glove=gl, cam=cam, y=label, signer=a.signer)
        rep += 1

glove.stop()
tracker.close()
cap.release()
cv2.destroyAllWindows()
print("Done. Next: python build_dataset.py")
