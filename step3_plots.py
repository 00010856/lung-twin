"""Step 3 figures: error comparison, and predicted vs true C on unseen patients."""
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from lungtwin.dataset import load
from lungtwin.models import MLP, LSTMNet
from lungtwin.train import Scaler

res = json.load(open("results.json"))
names = [r["model"] for r in res["test"]]
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, split, title in [(axes[0], "test", "Patients like the training set"), (axes[1], "ood", "Unseen patients (out of range)")]:
    x = np.arange(len(names))
    ax.bar(x - 0.18, [r["all"][0] for r in res[split]], 0.36, label="R")
    ax.bar(x + 0.18, [r["all"][1] for r in res[split]], 0.36, label="C")
    ax.set_xticks(x, ["Least squares", "MLP", "LSTM"]); ax.set_title(title); ax.set_ylabel("Median error (%)")
axes[0].legend(); fig.tight_layout(); fig.savefig("step3_errors.png", dpi=120)

train, ood = load("train"), load("ood"); sc = Scaler(train)
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(ood["y"][:, 1], ood["ls"][:, 1], s=8, label="Least squares")
for name, M in [("MLP", MLP), ("LSTM", LSTMNet)]:
    m = M(); m.load_state_dict(torch.load(f"{name.lower()}.pt")); m.eval()
    with torch.no_grad():
        ax.scatter(ood["y"][:, 1], sc.to_rc(m(*sc.inputs(ood)))[:, 1], s=8, label=name)
lim = [0.007, 0.016]; ax.plot(lim, lim, "k--", lw=1); ax.axvline(0.015, color="grey", ls=":")
ax.set_xlabel("True C (L/cmH2O)"); ax.set_ylabel("Estimated C"); ax.set_title("Stiffer lungs than any training patient")
ax.legend(); fig.tight_layout(); fig.savefig("step3_ood_scatter.png", dpi=120)
print("Saved step3_errors.png and step3_ood_scatter.png")
