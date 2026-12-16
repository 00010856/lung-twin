"""Step 1 demo: simulate two patients and recover their lung parameters."""
import matplotlib.pyplot as plt

from lungtwin.estimate import estimate_rc
from lungtwin.simulator import Patient, VentSettings, simulate

vent = VentSettings()
patients = {"Healthy (R=8, C=0.06)": Patient(8, 0.06), "Stiff ARDS lung (R=12, C=0.02)": Patient(12, 0.02)}

fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
for name, p in patients.items():
    s = simulate(p, vent, n_breaths=3, noise=0.3, seed=1)
    est = estimate_rc(s["paw"], s["flow"], s["volume"], s["insp"], vent.PEEP)
    print(f"{name:32s} -> estimated R={est['R']:.2f}, C={est['C']:.4f}")
    axes[0].plot(s["t"], s["paw"], label=name)
    axes[1].plot(s["t"], s["flow"])
    axes[2].plot(s["t"], s["volume"])
axes[0].set_ylabel("Pressure (cmH2O)"); axes[1].set_ylabel("Flow (L/s)"); axes[2].set_ylabel("Volume (L)")
axes[2].set_xlabel("Time (s)"); axes[0].legend(); fig.tight_layout()
fig.savefig("step1_waveforms.png", dpi=120)
print("Saved step1_waveforms.png")
