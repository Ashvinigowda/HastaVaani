"""Glove-only, camera-only and fusion models (PyTorch)."""
import torch
import torch.nn as nn
from config import GLOVE_DIM, CAM_DIM, SIGNS


class StreamEncoder(nn.Module):
    """One stream (glove or camera): frame-wise MLP -> bidirectional GRU -> attention pooling."""

    def __init__(self, in_dim, hidden=64, out_dim=96):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.1))
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        self.out = nn.Linear(2 * hidden, out_dim)

    def forward(self, x):
        h, _ = self.gru(self.proj(x))
        w = torch.softmax(self.att(h), dim=1)
        return torch.relu(self.out((w * h).sum(dim=1)))


def _present(x):
    """1 if the stream has any signal, 0 if it is entirely zero (missing)."""
    return (x.abs().sum(dim=(1, 2)) > 0).float()


class SignNet(nn.Module):
    """mode = 'glove' | 'camera' | 'fusion'.

    Fusion uses a confidence gate: it learns how much to trust each stream, and
    ignores a stream that is missing (glove unplugged, no hand in camera view).
    """

    def __init__(self, mode="fusion", n_classes=len(SIGNS), d=96):
        super().__init__()
        self.mode = mode
        if mode in ("glove", "fusion"):
            self.g_enc = StreamEncoder(GLOVE_DIM, out_dim=d)
        if mode in ("camera", "fusion"):
            self.c_enc = StreamEncoder(CAM_DIM, out_dim=d)
        if mode == "fusion":
            self.gate = nn.Sequential(nn.Linear(2 * d + 2, 32), nn.ReLU(), nn.Linear(32, 2))
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, g, c):
        if self.mode == "glove":
            return self.head(self.g_enc(g))
        if self.mode == "camera":
            return self.head(self.c_enc(c))
        hg, hc = self.g_enc(g), self.c_enc(c)
        pg, pc = _present(g), _present(c)
        logits = self.gate(torch.cat([hg, hc, pg[:, None], pc[:, None]], dim=1))
        mask = torch.stack([pg, pc], dim=1)
        logits = logits.masked_fill(mask == 0, -1e9)
        w = torch.softmax(logits, dim=1)          # (B, 2)
        fused = w[:, 0:1] * hg + w[:, 1:2] * hc
        return self.head(fused)
