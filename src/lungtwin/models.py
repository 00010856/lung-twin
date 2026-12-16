"""Step 3: neural networks that read a breath and predict (R, C).

Targets are predicted as log(R) and log(C) and standardised, because C spans
almost an order of magnitude and errors should be relative, not absolute.
"""
import torch
from torch import nn


class MLP(nn.Module):
    """Flattens the 3 x 128 waveform: ignores the order of time steps."""
    def __init__(self, n_points=128, n_scalars=2, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * n_points + n_scalars, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, x, s):
        return self.net(torch.cat([x.flatten(1), s], dim=1))


class LSTMNet(nn.Module):
    """Reads the breath as a sequence, in both directions.

    A first version used only the final hidden state of a one-way LSTM and failed
    (about 25% error): to estimate C it had to carry the inspiration slope through
    ~80 steps of expiration. Reading both ways and averaging the outputs over all
    time steps gives the head direct access to every phase of the breath.
    """
    def __init__(self, n_scalars=2, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=3, hidden_size=hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(4 * hidden + n_scalars, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x, s):
        out, (h, _) = self.lstm(x.transpose(1, 2))          # out: (batch, time, 2*hidden)
        last = torch.cat([h[0], h[1]], dim=1)                # final state of each direction
        return self.head(torch.cat([out.mean(1), last, s], dim=1))
