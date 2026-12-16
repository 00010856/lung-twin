"""Recover R and C from waveforms with least squares (the 'physics' method).

During inspiration:  P_aw - PEEP = (1/C) * V + R * Q
That is a linear model in the unknowns (1/C, R), so ordinary least squares solves it.
"""
import numpy as np


def estimate_rc(paw, flow, volume, insp, peep):
    mask = insp & (flow > 0)
    X = np.column_stack([volume[mask], flow[mask]])   # features: V, Q
    y = paw[mask] - peep                              # target: driving pressure
    (inv_c, R), *_ = np.linalg.lstsq(X, y, rcond=None)
    return {"R": float(R), "C": float(1.0 / inv_c)}


def estimate_quadratic(paw, flow, volume, insp, peep):
    """Same idea with an overdistension term: P_aw - PEEP = E1*V + E2*V^2 + R*Q."""
    mask = insp & (flow > 0)
    X = np.column_stack([volume[mask], volume[mask] ** 2, flow[mask]])
    (e1, e2, R), *_ = np.linalg.lstsq(X, paw[mask] - peep, rcond=None)
    return {"R": float(R), "C": float(1.0 / e1), "E2": float(e2)}
