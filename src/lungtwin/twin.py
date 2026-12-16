"""Step 4: the twin loop, on lungs the simple equation cannot describe.

Question the twin answers: "I observed one breath at the current settings.
If I change tidal volume and PEEP, what will the plateau pressure be?"
Plateau pressure (end-inspiratory alveolar pressure) above 30 cmH2O is the usual
lung-protective limit, so the twin also flags unsafe settings.

The data now comes from a NONLINEAR lung (E2 > 0: stiffer as it fills), while
the simple physics model assumes a linear one. Four predictors are compared:
  - linear physics : fit R, C by least squares, simulate the new settings
  - quadratic physics: fit R, C, E2 (the true model form; an upper bound)
  - MLP            : neural network from the observed breath + new settings
  - hybrid         : linear physics prediction + an MLP that learns its error
"""
from pathlib import Path

import numpy as np

from .estimate import estimate_quadratic, estimate_rc
from .simulator import Patient, VentSettings, simulate

N_POINTS = 128
FS = 100.0
SAFE_PPLAT = 30.0

RANGES = {"R": (4.0, 30.0), "C": (0.02, 0.09), "E2": (0.0, 40.0), "VT_new": (0.30, 0.65)}
# Out of distribution: stiffer, more nonlinear lungs and larger requested volumes.
OOD_RANGES = {"R": (4.0, 30.0), "C": (0.012, 0.02), "E2": (40.0, 70.0), "VT_new": (0.65, 0.80)}


def _second_breath(patient, vent, noise, seed):
    s = simulate(patient, vent, n_breaths=2, fs=FS, noise=noise, seed=seed)
    keep = s["t"] >= 60.0 / vent.RR
    return {k: v[keep] for k, v in s.items()}


def plateau(patient, vent):
    """Ground truth: highest alveolar pressure during the breath (noise-free)."""
    return float(_second_breath(patient, vent, 0.0, None)["palv"].max())


def _one_pair(rng, ranges, noise_max):
    p = Patient(R=rng.uniform(*ranges["R"]),
                C=float(np.exp(rng.uniform(*np.log(ranges["C"])))),
                E2=rng.uniform(*ranges["E2"]))
    rr = rng.uniform(12, 25)
    now = VentSettings(VT=rng.uniform(0.35, 0.50), RR=rr, IE=0.5, PEEP=rng.uniform(5, 10))
    new = VentSettings(VT=rng.uniform(*ranges["VT_new"]), RR=rr, IE=0.5, PEEP=rng.uniform(5, 15))

    b = _second_breath(p, now, rng.uniform(0, noise_max), int(rng.integers(1 << 31)))
    lin = estimate_rc(b["paw"], b["flow"], b["volume"], b["insp"], now.PEEP)
    quad = estimate_quadratic(b["paw"], b["flow"], b["volume"], b["insp"], now.PEEP)

    grid = np.linspace(0, len(b["paw"]) - 1, N_POINTS); idx = np.arange(len(b["paw"]))
    x = np.stack([np.interp(grid, idx, b["paw"] - now.PEEP), np.interp(grid, idx, b["flow"]),
                  np.interp(grid, idx, b["volume"])])
    scalars = np.array([60.0 / rr, now.PEEP, now.VT, new.VT, new.PEEP])
    return (x, scalars, plateau(p, new),
            plateau(Patient(max(lin["R"], 0.5), max(lin["C"], 1e-3)), new),
            plateau(Patient(max(quad["R"], 0.5), max(quad["C"], 1e-3), max(quad["E2"], 0.0)), new))


def make_split(n, seed, ranges=RANGES, noise_max=0.6):
    rng = np.random.default_rng(seed)
    X, S, y, lin, quad = zip(*(_one_pair(rng, ranges, noise_max) for _ in range(n)))
    f = lambda a: np.array(a, dtype=np.float32)
    return {"X": f(X), "S": f(S), "y": f(y), "lin": f(lin), "quad": f(quad)}


def build(out_dir="data_twin", sizes=(6000, 1000, 1000, 500)):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    splits = {"train": make_split(sizes[0], 11), "val": make_split(sizes[1], 12),
              "test": make_split(sizes[2], 13), "ood": make_split(sizes[3], 14, OOD_RANGES)}
    for k, d in splits.items():
        np.savez_compressed(out / f"{k}.npz", **d)
    return splits


if __name__ == "__main__":
    import time; t = time.time(); s = build()
    print({k: v["X"].shape for k, v in s.items()}, f"{time.time() - t:.0f}s")
