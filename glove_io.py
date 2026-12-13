"""Glove sources. All have the same interface:  start(), stop(), latest() -> (11,) array.

  SimulatedGlove : no hardware; pretends to perform a sign you choose (for testing)
  SerialGlove    : real ESP32 glove over USB serial (see firmware/glove.ino)
  NoGlove        : returns zeros, so the models run in camera-only mode
"""
import threading
import time
import numpy as np
from config import GLOVE_DIM, SEQ_LEN, WINDOW_SEC, SIGNS
from features import GloveCalibrator


class NoGlove:
    connected = False
    def start(self): pass
    def stop(self): pass
    def set_sign(self, idx): pass
    def latest(self): return np.zeros(GLOVE_DIM, dtype=np.float32)


class SimulatedGlove:
    """Plays back a synthetic glove recording of the chosen sign, in a loop."""
    connected = True

    def __init__(self, seed=1):
        from synthetic import new_signer
        self.rng = np.random.default_rng(seed)
        self.signer = new_signer(self.rng)
        self.seq = None
        self.t0 = time.time()
        self.set_sign(0)

    def set_sign(self, idx):
        from synthetic import generate_sample
        self.seq, _ = generate_sample(int(idx), self.signer, self.rng, T=SEQ_LEN)
        self.t0 = time.time()

    def start(self): pass
    def stop(self): pass

    def latest(self):
        frac = ((time.time() - self.t0) % WINDOW_SEC) / WINDOW_SEC
        return self.seq[min(int(frac * SEQ_LEN), SEQ_LEN - 1)].copy()


class SerialGlove:
    """Reads lines like  t_ms,f1,f2,f3,f4,f5,ax,ay,az,gx,gy,gz  from the ESP32."""
    connected = True

    def __init__(self, port, baud=115200):
        import serial
        self.ser = serial.Serial(port, baud, timeout=1)
        self.calib = GloveCalibrator.load()
        self.raw = np.zeros(GLOVE_DIM, dtype=np.float32)
        self._run = False
        self._lock = threading.Lock()

    def start(self):
        self._run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self._run:
            try:
                line = self.ser.readline().decode(errors="ignore").strip()
                parts = line.split(",")
                if len(parts) != GLOVE_DIM + 1:
                    continue
                vals = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                with self._lock:
                    self.raw = vals
            except (ValueError, OSError):
                continue

    def latest_raw(self):
        with self._lock:
            return self.raw.copy()

    def latest(self):
        return self.calib.apply(self.latest_raw())

    def stop(self):
        self._run = False
        self.ser.close()


def make_glove(kind, port=None):
    if kind == "serial":
        if not port:
            raise SystemExit("Give the serial port, e.g. --port COM3 or --port /dev/ttyUSB0")
        return SerialGlove(port)
    if kind == "sim":
        return SimulatedGlove()
    return NoGlove()
