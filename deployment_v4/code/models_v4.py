
import torch
import torch.nn as nn

from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)

N_CLASSES = 141
FEATURE_DIM = 308

class BiGRUAttention(nn.Module):

    def __init__(self):

        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(308, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2)
        )

        self.gru = nn.GRU(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )

        self.attention = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, N_CLASSES)
        )

    def forward(self, x, lengths):

        x = self.projection(x)

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        packed_out, _ = self.gru(packed)

        out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True
        )

        mask = (
            torch.arange(
                out.size(1),
                device=out.device
            )[None, :]
            < lengths.to(out.device)[:, None]
        )

        scores = self.attention(out).squeeze(-1)

        scores = scores.masked_fill(
            ~mask,
            float("-inf")
        )

        weights = torch.softmax(scores, dim=1)

        pooled = (
            out * weights.unsqueeze(-1)
        ).sum(dim=1)

        return self.classifier(pooled)




class CausalGRU(nn.Module):

    def __init__(self):

        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(308, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2)
        )

        self.gru = nn.GRU(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=False,
            dropout=0.2
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, N_CLASSES)
        )

    def forward(self, x, lengths):

        x = self.projection(x)

        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, hidden = self.gru(packed)

        return self.classifier(hidden[-1])

    def stream_step(self, x, hidden=None):

        if x.ndim == 2:
            x = x.unsqueeze(1)

        x = self.projection(x)

        out, hidden = self.gru(x, hidden)

        logits = self.classifier(out[:, -1])

        return logits, hidden




class CausalConv1d(nn.Module):

    def __init__(self, channels, kernel_size, dilation):

        super().__init__()

        self.padding = (kernel_size - 1) * dilation

        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            dilation=dilation
        )

    def forward(self, x):

        x = nn.functional.pad(
            x, (self.padding, 0)
        )

        return self.conv(x)


class TCNBlock(nn.Module):

    def __init__(self, channels, dilation):

        super().__init__()

        self.conv1 = CausalConv1d(
            channels, 3, dilation
        )

        self.conv2 = CausalConv1d(
            channels, 3, dilation
        )

        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

        self.dropout = nn.Dropout(0.2)
        self.activation = nn.GELU()

    def forward(self, x):

        residual = x

        out = self.conv1(x)

        out = self.norm1(
            out.transpose(1, 2)
        ).transpose(1, 2)

        out = self.dropout(
            self.activation(out)
        )

        out = self.conv2(out)

        out = self.norm2(
            out.transpose(1, 2)
        ).transpose(1, 2)

        out = self.dropout(out)

        return self.activation(out + residual)


class TCNModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(308, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2)
        )

        self.blocks = nn.Sequential(
            *[
                TCNBlock(128, dilation)
                for dilation in [1, 2, 4, 8, 16]
            ]
        )

        self.attention = nn.Sequential(
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, N_CLASSES)
        )

    def forward(self, x, lengths):

        x = self.projection(x)

        x = x.transpose(1, 2)

        x = self.blocks(x)

        x = x.transpose(1, 2)

        mask = (
            torch.arange(
                x.size(1),
                device=x.device
            )[None, :]
            < lengths.to(x.device)[:, None]
        )

        scores = self.attention(x).squeeze(-1)

        scores = scores.masked_fill(
            ~mask, float("-inf")
        )

        weights = torch.softmax(
            scores, dim=1
        )

        pooled = (
            x * weights.unsqueeze(-1)
        ).sum(dim=1)

        return self.classifier(pooled)




