import numpy as np
import pytest

from lungtwin.estimate import estimate_quadratic
from lungtwin.simulator import Patient, VentSettings, simulate
from lungtwin.twin import make_split, plateau


def test_linear_lung_unchanged_when_e2_is_zero():
    vent = VentSettings()
    a = simulate(Patient(10, 0.05), vent)["paw"]
    b = simulate(Patient(10, 0.05, E2=0.0), vent)["paw"]
    assert np.allclose(a, b)


def test_overdistension_raises_plateau():
    vent = VentSettings(VT=0.6)
    assert plateau(Patient(10, 0.05, E2=30), vent) > plateau(Patient(10, 0.05), vent) + 5


def test_quadratic_fit_recovers_e2():
    vent = VentSettings(VT=0.5)
    s = simulate(Patient(10, 0.04, E2=25), vent, n_breaths=2)
    est = estimate_quadratic(s["paw"], s["flow"], s["volume"], s["insp"], vent.PEEP)
    assert est["E2"] == pytest.approx(25, rel=0.05)


def test_linear_physics_underestimates_nonlinear_lungs():
    d = make_split(100, seed=3)
    assert (d["y"] - d["lin"]).mean() > 0.5
