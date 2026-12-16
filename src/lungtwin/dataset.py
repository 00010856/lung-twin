"""Step 2: a reproducible dataset of simulated patients.

Each sample is ONE breath, resampled to a fixed length (N_POINTS) so every
sample has the same shape whatever the respiratory rate. Inputs are the three
waveforms; targets are the patient's true R and C.

The least-squares estimate is computed on the ORIGINAL waveform and stored too,
so the neural networks can be compared with the physics method sample by sample.
"""
from pathlib import Path

import numpy as np

from .estimate import estimate_rc
from .simulator import Patient, VentSettings, simulate

N_POINTS = 128
FS = 100.0

# "In range" patients: what the networks are trained on.
RANGES = {"R": (4.0, 30.0), "C": (0.015, 0.09)}
# Out-of-distribution patients: never seen in training, to test generalisation.
OOD_RANGES = {"R": (30.0, 45.0), "C": (0.008, 0.015)}


def _one_sample(rng, ranges, noise_max):
    R = rng.uniform(*ranges["R"])
    C = np.exp(rng.uniform(np.log(ranges["C"][0]), np.log(ranges["C"][1])))  # log-uniform
    vent = VentSettings(VT=rng.uniform(0.35, 0.60), RR=rng.uniform(12, 25),
                        IE=rng.uniform(0.33, 0.67), PEEP=rng.uniform(5, 12))
    noise = rng.uniform(0, noise_max)
    s = simulate(Patient(R, C), vent, n_breaths=2, fs=FS, noise=noise, seed=int(rng.integers(1 << 31)))

    # keep the second breath (the first starts from an empty lung)
    T = 60.0 / vent.RR
    keep = s["t"] >= T
    paw, flow, vol, insp = (s[k][keep] for k in ("paw", "flow", "volume", "insp"))

    ls = estimate_rc(paw, flow, vol, insp, vent.PEEP)

    grid = np.linspace(0, len(paw) - 1, N_POINTS)
    idx = np.arange(len(paw))
    x = np.stack([np.interp(grid, idx, paw - vent.PEEP),   # pressure above PEEP
                  np.interp(grid, idx, flow),
                  np.interp(grid, idx, vol)])
    scalars = np.array([T, vent.PEEP])                     # breath duration is lost by resampling, so pass it
    return x, scalars, np.array([R, C]), np.array([ls["R"], ls["C"]]), noise


def make_split(n, seed, ranges=RANGES, noise_max=0.6):
    rng = np.random.default_rng(seed)
    out = [_one_sample(rng, ranges, noise_max) for _ in range(n)]
    X, S, Y, LS, NZ = (np.array(a, dtype=np.float32) for a in zip(*out))
    return {"X": X, "S": S, "y": Y, "ls": LS, "noise": NZ}


def build(out_dir="data", sizes=(8000, 1000, 1000, 500)):
    """Train / val / test come from different seeds, so no patient appears twice."""
    out = Path(out_dir); out.mkdir(exist_ok=True)
    splits = {"train": make_split(sizes[0], seed=1), "val": make_split(sizes[1], seed=2),
              "test": make_split(sizes[2], seed=3), "ood": make_split(sizes[3], seed=4, ranges=OOD_RANGES)}
    for name, d in splits.items():
        np.savez_compressed(out / f"{name}.npz", **d)
    return splits


def load(name, data_dir="data"):
    with np.load(Path(data_dir) / f"{name}.npz") as f:
        return {k: f[k] for k in f.files}


if __name__ == "__main__":
    s = build()
    print({k: v["X"].shape for k, v in s.items()})
