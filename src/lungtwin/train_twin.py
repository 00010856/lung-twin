"""Train the pure MLP and the hybrid (physics + MLP correction) for the twin loop."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .twin import SAFE_PPLAT

torch.manual_seed(0)


def load(name, d="data_twin"):
    with np.load(Path(d) / f"{name}.npz") as f:
        return {k: f[k] for k in f.files}


def features(d, hybrid):
    """Flattened breath + settings; the hybrid also sees the physics prediction."""
    cols = [d["X"].reshape(len(d["X"]), -1), d["S"]] + ([d["lin"][:, None]] if hybrid else [])
    return np.concatenate(cols, axis=1)


class Net(nn.Module):
    def __init__(self, n_in, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(1)


def train(train, val, hybrid, epochs=60, lr=2e-3, batch=128):
    Xt, Xv = features(train, hybrid), features(val, hybrid)
    # hybrid learns the physics model's ERROR; the pure MLP learns the pressure itself
    yt = train["y"] - train["lin"] if hybrid else train["y"]
    yv = val["y"] - val["lin"] if hybrid else val["y"]
    xm, xs = Xt.mean(0), Xt.std(0) + 1e-6; ym, ys = yt.mean(), yt.std()
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    xt, xv, tt, tv = T((Xt - xm) / xs), T((Xv - xm) / xs), T((yt - ym) / ys), T((yv - ym) / ys)
    model = Net(Xt.shape[1]); opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs); best, state = 1e9, None
    for _ in range(epochs):
        model.train(); perm = torch.randperm(len(xt))
        for i in range(0, len(xt), batch):
            b = perm[i:i + batch]; loss = nn.functional.mse_loss(model(xt[b]), tt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step(); model.eval()
        with torch.no_grad():
            v = nn.functional.mse_loss(model(xv), tv).item()
        if v < best:
            best, state = v, {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state); model.eval()

    def predict(d):
        with torch.no_grad():
            out = model(T((features(d, hybrid) - xm) / xs)).numpy() * ys + ym
        return out + d["lin"] if hybrid else out
    return predict


def report(name, pred, d):
    err = np.abs(pred - d["y"]); unsafe = d["y"] > SAFE_PPLAT; flagged = pred > SAFE_PPLAT
    return {"model": name, "mae": round(float(err.mean()), 2), "p95": round(float(np.percentile(err, 95)), 2),
            "unsafe_cases": int(unsafe.sum()), "missed_unsafe": int((unsafe & ~flagged).sum()),
            "false_alarms": int((~unsafe & flagged).sum())}


def main():
    tr, va, te, ood = (load(s) for s in ("train", "val", "test", "ood"))
    mlp, hyb = train(tr, va, hybrid=False), train(tr, va, hybrid=True)
    res = {}
    for split, d in (("test", te), ("ood", ood)):
        res[split] = [report("Linear physics", d["lin"], d), report("Quadratic physics (true form)", d["quad"], d),
                      report("MLP only", mlp(d), d), report("Hybrid (physics + MLP)", hyb(d), d)]
    json.dump(res, open("results_twin.json", "w"), indent=2)
    for split, rows in res.items():
        print(f"\n{split.upper()}  plateau pressure error (cmH2O) and safety flags (> {SAFE_PPLAT:.0f} cmH2O)")
        for r in rows:
            print(f"  {r['model']:32s} MAE {r['mae']:5.2f}  95th pct {r['p95']:5.2f}  "
                  f"missed unsafe {r['missed_unsafe']:3d}/{r['unsafe_cases']}  false alarms {r['false_alarms']}")


if __name__ == "__main__":
    main()
