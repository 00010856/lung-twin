"""Single-compartment lung model under volume-controlled ventilation.

The lung is a balloon (compliance C) behind a tube (resistance R):

    alveolar pressure   P_alv = PEEP + V / C + E2 * V**2   (E2 = 0: linear lung)
    airway pressure     P_aw  = P_alv + R * Q        (equation of motion)

Inspiration: the ventilator pushes a constant flow Q = VT / Ti.
Expiration: the valve opens to PEEP and the lung empties on its own,
            so Q = -(P_alv - PEEP) / R  ->  V decays with time constant tau = R * C.

Units: pressure cmH2O, volume L, flow L/s, R cmH2O/(L/s), C L/cmH2O.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Patient:
    R: float  # airway resistance, cmH2O/(L/s). Healthy ~5-10, obstructed ~20+
    C: float  # respiratory compliance, L/cmH2O. Healthy ~0.05-0.08, stiff (ARDS) ~0.02
    E2: float = 0.0  # overdistension, cmH2O/L^2: the lung gets stiffer as it fills (0 = linear lung)


@dataclass
class VentSettings:
    VT: float = 0.45    # tidal volume, L
    RR: float = 15.0    # respiratory rate, breaths/min
    IE: float = 0.5     # inspiration / expiration time ratio (1:2)
    PEEP: float = 5.0   # positive end-expiratory pressure, cmH2O


def simulate(patient: Patient, vent: VentSettings, n_breaths: int = 3,
             fs: float = 100.0, noise: float = 0.0, seed: int | None = None) -> dict:
    """Simulate airway pressure, flow and volume sampled at fs Hz.

    Returns a dict of numpy arrays: t, paw, flow, volume, insp (True during inspiration).
    """
    rng = np.random.default_rng(seed)
    T = 60.0 / vent.RR                  # one breath, s
    Ti = T * vent.IE / (1 + vent.IE)    # inspiratory time, s
    q_insp = vent.VT / Ti               # constant inspiratory flow, L/s
    dt = 1.0 / fs

    n = int(round(n_breaths * T * fs))
    t = np.arange(n) * dt
    V = np.zeros(n)
    Q = np.zeros(n)
    insp = (t % T) < Ti

    for k in range(1, n):
        if insp[k]:
            Q[k] = q_insp
        else:
            p_el = V[k - 1] / patient.C + patient.E2 * V[k - 1] ** 2
            Q[k] = -p_el / patient.R                       # passive emptying
        V[k] = max(V[k - 1] + Q[k] * dt, 0.0)
        if insp[k] and not insp[k - 1]:
            V[k] = V[k - 1] + Q[k] * dt                    # new breath starts from what is left

    p_alv = vent.PEEP + V / patient.C + patient.E2 * V ** 2
    paw = np.where(insp, p_alv + patient.R * Q, vent.PEEP)

    if noise > 0:
        paw = paw + rng.normal(0, noise, n)
        Q = Q + rng.normal(0, noise * 0.01, n)
    return {"t": t, "paw": paw, "flow": Q, "volume": V, "insp": insp, "palv": p_alv}
