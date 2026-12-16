import numpy as np
import pytest

from lungtwin.estimate import estimate_rc
from lungtwin.simulator import Patient, VentSettings, simulate


@pytest.mark.parametrize("R,C", [(5, 0.06), (10, 0.05), (20, 0.03), (8, 0.02)])
def test_least_squares_recovers_patient(R, C):
    vent = VentSettings()
    s = simulate(Patient(R, C), vent, n_breaths=3)
    est = estimate_rc(s["paw"], s["flow"], s["volume"], s["insp"], vent.PEEP)
    assert est["R"] == pytest.approx(R, rel=0.02)
    assert est["C"] == pytest.approx(C, rel=0.02)


def test_delivered_tidal_volume():
    vent = VentSettings(VT=0.5)
    s = simulate(Patient(10, 0.05), vent, n_breaths=1)
    assert s["volume"].max() == pytest.approx(0.5, rel=0.02)


def test_stiff_lung_needs_more_pressure():
    vent = VentSettings()
    healthy = simulate(Patient(10, 0.06), vent)["paw"].max()
    stiff = simulate(Patient(10, 0.02), vent)["paw"].max()
    assert stiff > healthy + 10


def test_estimate_is_robust_to_noise():
    vent = VentSettings()
    s = simulate(Patient(12, 0.04), vent, n_breaths=5, noise=0.3, seed=0)
    est = estimate_rc(s["paw"], s["flow"], s["volume"], s["insp"], vent.PEEP)
    assert est["R"] == pytest.approx(12, rel=0.10)
    assert est["C"] == pytest.approx(0.04, rel=0.10)
