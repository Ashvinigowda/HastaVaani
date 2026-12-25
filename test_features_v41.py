
import numpy as np

from features_v4 import FeatureExtractorV4
from features_v41 import FeatureExtractorV41

old = FeatureExtractorV4()
new = FeatureExtractorV41()

rng = np.random.default_rng(42)

# Synthetic landmarks
hand = rng.uniform(
    0.3, 0.6, (21, 3)
).astype(np.float32)

face = rng.uniform(
    0.3, 0.6, (468, 3)
).astype(np.float32)

# Define forehead and chin
face[10] = [0.5, 0.2, 0.0]
face[152] = [0.5, 0.6, 0.0]

hands = {"Right": hand}

# Test 1: Feature dimensions
x = new.extract(hands, face, now=1.0)
baseline = old.extract(hands, face, now=1.0)

assert x.shape == (334,)
print("PASS 1: Feature dimension")

# Test 2: Finite values
assert np.isfinite(x).all()
print("PASS 2: All values finite")

# Test 3: Preserve original features
assert np.allclose(x[:308], baseline)
print("PASS 3: Original V4 features preserved")

# Test 4: Missing left hand
assert np.all(x[308:321] == 0)
print("PASS 4: Missing left hand")

# Test 5: Right-hand extra features
assert np.any(x[321:334] != 0)
print("PASS 5: Right-hand extra features")

# Test 6: Initial velocity
assert np.allclose(x[329:333], 0)
print("PASS 6: Initial velocity")

# Test 7: Hand movement
moved = hand.copy()
moved[:, 0] += 0.05

y = new.extract(
    {"Right": moved},
    face,
    now=1.05
)

assert np.any(
    np.abs(y[329:333]) > 0
)
print("PASS 7: Face-relative velocity")

# Test 8: Fingertip near chin
new.reset()

near_chin = hand.copy()
near_chin[8, :2] = face[152, :2]

z = new.extract(
    {"Right": near_chin},
    face,
    now=2.0
)

assert np.isclose(z[322], 0)
print("PASS 8: Fingertip-to-chin distance")

# Test 9: Missing face
z = new.extract(
    hands,
    None,
    now=2.05
)

assert np.all(z[308:334] == 0)
print("PASS 9: Missing face handling")

# Test 10: Both hands
z = new.extract(
    {"Left": hand, "Right": moved},
    face,
    now=2.10
)

assert np.any(z[308:321] != 0)
assert np.any(z[321:334] != 0)
print("PASS 10: Both hands")

# Test 11: Reset motion history
new.reset()

z = new.extract(
    hands,
    face,
    now=3.0
)

assert np.allclose(z[329:333], 0)
print("PASS 11: Motion history reset")

print("\n" + "=" * 45)
print("ALL 11 TESTS PASSED")
print("V4.1 FEATURE EXTRACTOR VERIFIED")
print("=" * 45)
