"""Step 4 demo: a what-if curve for one patient, and the error comparison chart."""
import json

import matplotlib.pyplot as plt
import numpy as np

from lungtwin.estimate import estimate_rc
from lungtwin.simulator import Patient, VentSettings
from lungtwin.train_twin import load, train
from lungtwin.twin import N_POINTS, SAFE_PPLAT, _second_breath, plateau

tr, va = load("train"), load("val")
hybrid = train(tr, va, hybrid=True)

# One stiff, nonlinear patient, observed once at the current settings.
patient = Patient(R=12, C=0.03, E2=30)
now = VentSettings(VT=0.40, RR=18, IE=0.5, PEEP=8)
b = _second_breath(patient, now, noise=0.3, seed=0)
lin = estimate_rc(b["paw"], b["flow"], b["volume"], b["insp"], now.PEEP)
grid = np.linspace(0, len(b["paw"]) - 1, N_POINTS); idx = np.arange(len(b["paw"]))
x = np.stack([np.interp(grid, idx, b["paw"] - now.PEEP), np.interp(grid, idx, b["flow"]),
              np.interp(grid, idx, b["volume"])])

vts = np.linspace(0.30, 0.65, 15)
fig, ax = plt.subplots(figsize=(8, 5))
for peep, color in [(5, "tab:blue"), (10, "tab:orange"), (15, "tab:green")]:
    news = [VentSettings(VT=v, RR=now.RR, IE=0.5, PEEP=peep) for v in vts]
    truth = [plateau(patient, n) for n in news]
    linear = [plateau(Patient(lin["R"], lin["C"]), n) for n in news]
    d = {"X": np.repeat(x[None], len(news), 0).astype(np.float32),
         "S": np.array([[60 / now.RR, now.PEEP, now.VT, n.VT, n.PEEP] for n in news], dtype=np.float32),
         "lin": np.array(linear, dtype=np.float32)}
    ax.plot(vts, truth, color=color, lw=2, label=f"PEEP {peep}: true")
    ax.plot(vts, linear, color=color, ls=":", label=f"PEEP {peep}: linear physics")
    ax.plot(vts, hybrid(d), color=color, ls="--", label=f"PEEP {peep}: hybrid")
ax.axhline(SAFE_PPLAT, color="red", lw=1); ax.text(0.305, SAFE_PPLAT + 0.5, "30 cmH2O safety limit", color="red")
ax.set_xlabel("New tidal volume (L)"); ax.set_ylabel("Plateau pressure (cmH2O)")
ax.set_title("What if? One stiff, nonlinear lung (R=12, C=0.03, E2=30)")
ax.legend(fontsize=7, ncol=3); fig.tight_layout(); fig.savefig("step4_whatif.png", dpi=120)

res = json.load(open("results_twin.json"))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, split, title in [(axes[0], "test", "Patients like the training set"), (axes[1], "ood", "Unseen: stiffer, more nonlinear, larger volumes")]:
    names = ["Linear\nphysics", "Quadratic\nphysics", "MLP\nonly", "Hybrid"]
    ax.bar(names, [r["mae"] for r in res[split]], color=["#999", "#555", "tab:orange", "tab:green"])
    ax.set_ylabel("Mean abs. error (cmH2O)"); ax.set_title(title)
fig.tight_layout(); fig.savefig("step4_errors.png", dpi=120)
print("Saved step4_whatif.png and step4_errors.png")
