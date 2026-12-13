"""Glove calibration (only needed with the real glove).
Run:  python calibrate.py --port COM3
"""
import argparse
import time
from glove_io import SerialGlove
from features import GloveCalibrator
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--port", required=True)
a = ap.parse_args()

g = SerialGlove(a.port)
g.start()
time.sleep(1.0)


def grab(msg, secs=3):
    input(f"{msg}  Press Enter, then hold still for {secs} seconds...")
    out, t0 = [], time.time()
    while time.time() - t0 < secs:
        out.append(g.latest_raw())
        time.sleep(0.02)
    return np.array(out)


open_s = grab("Hold your hand fully OPEN.")
fist_s = grab("Make a tight FIST.")
c = GloveCalibrator()
c.fit(open_s, fist_s)
c.save()
print("Saved data/glove_calib.json")
print("open:", c.open.round(0), "fist:", c.fist.round(0))
g.stop()
