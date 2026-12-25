
import numpy as np

from inference_v4 import InferenceV4

engine = InferenceV4()

print("\nTEST 1: Model loading")
print("PASSED")

print("\nTEST 2: Normalization")

features = np.zeros(
    (50, 308), dtype=np.float32
)

normalized = engine.normalize(features)

assert normalized.shape == (50, 308)
assert np.isfinite(normalized).all()
assert np.all(normalized == 0)

print("Shape:", normalized.shape)
print("PASSED")

print("\nTEST 3: No-hand rejection")

result = engine.predict(features)

print(result)

assert result["accepted"] is False
assert result["label"] is None

print("PASSED")

print("\nTEST 4: Model forward pass")

features[:, 305] = 1
features[:, 307] = 1

result = engine.predict(features)

print("Prediction:", result["label"])
print("Confidence:", result["confidence"])
print("Accepted:", result["accepted"])
print("Latency:", result["latency_ms"], "ms")

assert len(result["top3"]) == 3

print("PASSED")

print("\nALL BASIC INFERENCE TESTS PASSED")