"""Train glove-only, camera-only and fusion models and print a comparison table.

Test signers are never used in training, so the accuracy shows how the model
behaves with people it has not seen.
"""
import argparse
import csv
import os
import numpy as np
import torch
import torch.nn as nn
from config import DATASET_PATH, MODEL_DIR, SIGNS
from models import SignNet

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=DATASET_PATH)
ap.add_argument("--mode", default="all", choices=["all", "glove", "camera", "fusion"])
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--test-signers", type=int, default=3)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
d = np.load(a.data)
G, C, Y, S = d["glove"], d["cam"], d["y"], d["signer"]
signers = np.unique(S)
test_ids = signers[-a.test_signers:]
te = np.isin(S, test_ids)
tr = ~te
print(f"Samples: {len(Y)} | train signers: {len(signers) - len(test_ids)} | test signers: {len(test_ids)}")


def fit_norm(x):
    rows = x[tr].reshape(-1, x.shape[-1])
    rows = rows[np.abs(rows).sum(1) > 0]            # ignore missing frames
    if len(rows) == 0:                              # stream not recorded (e.g. camera-only data)
        return np.zeros(x.shape[-1], np.float32), np.ones(x.shape[-1], np.float32)
    return rows.mean(0), rows.std(0) + 1e-6


def norm(x, mean, std):
    mask = (np.abs(x).sum(-1, keepdims=True) > 0)
    return (((x - mean) / std) * mask).astype(np.float32)


gm, gs = fit_norm(G)
cm, cs = fit_norm(C)
Gn, Cn = norm(G, gm, gs), norm(C, cm, cs)


def tt(x): return torch.tensor(x)


def augment(g, c, fusion):
    g = g + 0.05 * torch.randn_like(g) * (g.abs().sum(-1, keepdim=True) > 0)
    c = c + 0.05 * torch.randn_like(c) * (c.abs().sum(-1, keepdim=True) > 0)
    drop = (torch.rand(c.shape[0], c.shape[1], 1) < 0.08).float()    # random missing camera frames
    c = c * (1 - drop)
    if fusion:                                                       # modality dropout
        r = torch.rand(g.shape[0], 1, 1)
        g = g * (r > 0.15).float()
        c = c * ((r < 0.85) | (r <= 0.15)).float()                   # never drop both
    return g, c


def predict(model, g, c):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(g), 256):
            out.append(model(g[i:i + 256], c[i:i + 256]).argmax(1))
    return torch.cat(out).numpy()


def train_one(mode):
    model = SignNet(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    g, c, y = tt(Gn[tr]), tt(Cn[tr]), tt(Y[tr])
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(y))
        total = 0.0
        for i in range(0, len(y), 64):
            idx = perm[i:i + 64]
            gb, cb = augment(g[idx], c[idx], mode == "fusion")
            loss = lossf(model(gb, cb), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        sched.step()
        if (ep + 1) % 10 == 0:
            print(f"  [{mode}] epoch {ep + 1}/{a.epochs} loss {total / len(y):.3f}")
    return model


def conditions():
    g, c, y = tt(Gn[te]), tt(Cn[te]), Y[te]
    # camera degraded: half of the frames lose the hand (like poor light / occlusion)
    mask = (torch.rand(c.shape[0], c.shape[1], 1) > 0.5).float()
    return y, {
        "normal": (g, c),
        "camera missing": (g, torch.zeros_like(c)),
        "glove missing": (torch.zeros_like(g), c),
        "camera degraded": (g, c * mask),
    }


modes = ["glove", "camera", "fusion"] if a.mode == "all" else [a.mode]
os.makedirs(MODEL_DIR, exist_ok=True)
y_test, conds = conditions()
rows, preds_fusion = [], None
for m in modes:
    print(f"Training {m} model...")
    model = train_one(m)
    res = {"model": m}
    for name, (g, c) in conds.items():
        p = predict(model, g, c)
        res[name] = round(float((p == y_test).mean()) * 100, 1)
        if m == "fusion" and name == "normal":
            preds_fusion = p
    rows.append(res)
    torch.save({"state": model.state_dict(), "mode": m, "gm": gm, "gs": gs, "cm": cm, "cs": cs},
               os.path.join(MODEL_DIR, f"{m}.pt"))

cols = ["model", "normal", "camera degraded", "camera missing", "glove missing"]
print("\nAccuracy (%) on unseen signers")
print(" | ".join(f"{c:>16}" for c in cols))
for r in rows:
    print(" | ".join(f"{str(r[c]):>16}" for c in cols))
with open("results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
print("\nSaved results.csv and models/*.pt")

if preds_fusion is not None:
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        n = len(SIGNS)
        cmx = np.zeros((n, n), int)
        for t, p in zip(y_test, preds_fusion): cmx[t, p] += 1
        plt.figure(figsize=(7, 6)); plt.imshow(cmx, cmap="Blues")
        plt.xticks(range(n), SIGNS, rotation=60, ha="right"); plt.yticks(range(n), SIGNS)
        plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Fusion model confusion matrix")
        plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=150)
        print("Saved confusion_matrix.png")
    except Exception as e:
        print("Skipped confusion matrix:", e)
