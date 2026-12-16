"""Train the MLP and the LSTM, then compare them with least squares."""
import json

import numpy as np
import torch
from torch import nn

from .dataset import load
from .models import MLP, LSTMNet

torch.manual_seed(0)


class Scaler:
    """Standardise inputs and log-targets with statistics from the TRAIN split only."""
    def __init__(self, train):
        self.xm = train["X"].mean(axis=(0, 2), keepdims=True); self.xs = train["X"].std(axis=(0, 2), keepdims=True)
        self.sm = train["S"].mean(0); self.ss = train["S"].std(0)
        ly = np.log(train["y"]); self.ym = ly.mean(0); self.ys = ly.std(0)

    def inputs(self, d):
        return (torch.tensor((d["X"] - self.xm) / self.xs), torch.tensor((d["S"] - self.sm) / self.ss))

    def target(self, d):
        return torch.tensor((np.log(d["y"]) - self.ym) / self.ys, dtype=torch.float32)

    def to_rc(self, out):
        return np.exp(out.detach().numpy() * self.ys + self.ym)


def fit(model, sc, train, val, epochs=40, lr=3e-3, batch=128):
    xt, st = sc.inputs(train); yt = sc.target(train)
    xv, sv = sc.inputs(val); yv = sc.target(val)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state = float("inf"), None
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(xt))
        for i in range(0, len(xt), batch):
            b = perm[i:i + batch]
            loss = nn.functional.mse_loss(model(xt[b], st[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(model(xv, sv), yv).item()
        if v < best:   # keep the epoch with the best VALIDATION loss (early-stopping style)
            best, best_state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best


def mape(pred, true):
    """Median absolute percentage error per parameter: robust to a few bad cases."""
    return (np.median(np.abs(pred - true) / true, axis=0) * 100).round(2)


def evaluate(name, pred, d):
    lo = d["noise"] < 0.2; hi = d["noise"] >= 0.4
    return {"model": name, "all": mape(pred, d["y"]).tolist(),
            "low_noise": mape(pred[lo], d["y"][lo]).tolist(), "high_noise": mape(pred[hi], d["y"][hi]).tolist()}


def main():
    train, val, test, ood = (load(s) for s in ("train", "val", "test", "ood"))
    sc = Scaler(train)
    results = {"test": [evaluate("Least squares (physics)", test["ls"], test)],
               "ood": [evaluate("Least squares (physics)", ood["ls"], ood)]}
    for name, model in [("MLP", MLP()), ("LSTM", LSTMNet())]:
        model, v = fit(model, sc, train, val)
        torch.save(model.state_dict(), f"{name.lower()}.pt")
        model.eval()
        with torch.no_grad():
            for split, d in (("test", test), ("ood", ood)):
                results[split].append(evaluate(name, sc.to_rc(model(*sc.inputs(d))), d))
        print(f"{name}: best val loss {v:.4f}")
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    for split, rows in results.items():
        print(f"\n{split.upper()}  median % error [R, C]")
        for r in rows:
            f = lambda v: f"R {v[0]:5.2f}%  C {v[1]:5.2f}%"
            print(f"  {r['model']:26s} all: {f(r['all'])} | low noise: {f(r['low_noise'])} | high noise: {f(r['high_noise'])}")


if __name__ == "__main__":
    main()
