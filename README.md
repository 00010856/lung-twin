# Lung Twin

A small digital twin of a mechanically ventilated lung. It simulates a patient's lungs on a ventilator with a physics model, then estimates the patient's lung parameters from the waveforms. First this is done with physics (least squares), and later with a neural network, so the two can be compared.

## Roadmap

- [x] **Step 1: physics.** A single-compartment lung model under volume-controlled ventilation, plus least-squares estimation of resistance R and compliance C. Tested.
- [x] **Step 2: dataset.** Simulate thousands of patients with random R, C, noise and ventilator settings, and save them in a reproducible way (fixed seeds, train/val/test split by patient).
- [x] **Step 3: neural network.** An MLP, then an LSTM (PyTorch) that reads raw waveforms and predicts R and C. Compare it with least squares on clean data, noisy data and out-of-range patients.
- [x] **Step 4: model mismatch + twin loop.** Generate data with a two-compartment or pressure-dependent lung that the simple equation can't describe, and see whether the networks then beat least squares. Then, given a new patient's estimated R and C, predict the peak pressure for different ventilator settings ("what if PEEP = 10?"), and flag settings that are physiologically unsafe.
- [ ] **Step 5: app.** A FastAPI back end and a small React dashboard: upload or simulate waveforms, see the estimates and the what-if curves.
- [ ] **Step 6: LLM explanation.** An LLM writes a short plain-language summary of the estimate, and rule-based checks reject any number it states that doesn't match the model output.

## Results (steps 2–3)

The dataset has 8,000 training, 1,000 validation and 1,000 test patients, plus 500 out-of-distribution (OOD) patients. The OOD patients have stiffer lungs (C 0.008–0.015) and higher resistance (R 30–45) than anyone in training. Each split comes from its own random seed, so no patient appears in two splits. Each sample is one breath resampled to 128 points, with breath duration and PEEP passed as extra inputs. Measurement noise is random (pressure σ 0–0.6 cmH2O).

The table shows median relative error on R and C.

**Test patients (same ranges as training)**

| Method | R | C | R, high noise | C, high noise |
|---|---|---|---|---|
| Least squares (physics) | 0.49% | 0.41% | 0.95% | 0.72% |
| MLP | 0.57% | 0.56% | 0.75% | 0.63% |
| LSTM | 0.57% | 0.48% | 0.88% | 0.62% |

**Out-of-distribution patients**

| Method | R | C | R, high noise | C, high noise |
|---|---|---|---|---|
| Least squares (physics) | 0.21% | 0.14% | 0.45% | 0.27% |
| MLP | 4.79% | 8.08% | 4.63% | 7.88% |
| LSTM | 9.11% | 12.58% | 9.93% | 13.08% |

![errors](step3_errors.png)
![ood](step3_ood_scatter.png)

**What this shows**

- **Within the training range, both networks match the physics method** (about 0.5% error). Under the heaviest noise they are as good or slightly better, because they learn to average the noise out.
- **Outside the training range, the networks fail and physics does not.** For lungs stiffer than any they were trained on, the LSTM overestimates C by 9–13%: it pulls predictions back toward values it has seen. Least squares stays under 0.3%, because it uses the equation itself rather than learned examples. This is why digital twins combine both methods: a learned model needs physics, or at least a check against physics, before it can be trusted on a new patient.
- **The first LSTM failed** (about 25% error) because it used only its final hidden state, which had to carry the inspiration slope through about 80 steps of expiration. A bidirectional LSTM with mean pooling over time fixed it (see `models.py`).

**Limits.** The data is synthetic, and least squares is given the exact model that generated it, so it is expected to win here. A real lung is not a single balloon. The next step adds a model mismatch to see whether the networks then do better than the physics method.

## Results (step 4): the twin loop on realistic lungs

The lungs now stiffen as they fill (overdistension, `P_alv = PEEP + V/C + E2·V²`), which the simple equation can't describe. From **one observed breath** at the current settings, the twin predicts the **plateau pressure at new settings** (tidal volume and PEEP), and flags any setting above **30 cmH2O**, the usual lung-protective limit.

Four predictors are compared:
- **Linear physics:** fit R and C with least squares, then simulate the new settings.
- **Quadratic physics:** fit R, C and E2. This is the true model form, so it's an upper bound.
- **MLP only:** a neural network from the observed breath plus the new settings.
- **Hybrid:** the linear physics prediction plus an MLP trained to predict its error.

**Test patients (6,000 training pairs, 1,000 test pairs)**

| Method | MAE (cmH2O) | 95th percentile | Unsafe settings missed | False alarms |
|---|---|---|---|---|
| Linear physics | 1.22 | 4.11 | 51 / 355 | 5 |
| Quadratic physics (true form) | 0.18 | 0.69 | 0 / 355 | 2 |
| MLP only | 0.45 | 1.27 | 5 / 355 | 8 |
| Hybrid (physics + MLP) | 0.21 | 0.64 | 2 / 355 | 2 |

**Unseen patients: stiffer, more nonlinear, larger requested volumes**

| Method | MAE (cmH2O) | 95th percentile | Unsafe settings missed | False alarms |
|---|---|---|---|---|
| Linear physics | 11.91 | 18.32 | 0 / 500 | 0 |
| Quadratic physics (true form) | 0.44 | 1.33 | 0 / 500 | 0 |
| MLP only | 9.53 | 17.98 | 0 / 500 | 0 |
| Hybrid (physics + MLP) | 1.48 | 3.85 | 0 / 500 | 0 |

![what-if](step4_whatif.png)
![errors](step4_errors.png)

**What this shows**

- **A wrong physics model is dangerous.** The linear model underestimates plateau pressure at large volumes, so it would have called **51 of 355 unsafe settings safe**.
- **The hybrid fixes most of that.** It misses 2, and it is almost as accurate as the true-form physics (0.21 vs 0.18 cmH2O).
- **Outside the training range, the pure MLP breaks down** (9.5 cmH2O error, close to the wrong linear model). **The hybrid stays at 1.5**, because physics still carries the prediction and the network only corrects it.
- **Honest notes:**
  - All unseen patients are unsafe, so that split cannot measure missed alarms; only the error columns are meaningful there.
  - The quadratic physics model wins because it knows the true equation. Real lungs don't come with their equation, which is why the hybrid matters.

## The model

```
P_alv = PEEP + V / C            alveolar pressure
P_aw  = P_alv + R * Q           airway pressure (equation of motion)
inspiration: Q = VT / Ti        constant flow from the ventilator
expiration:  Q = -(P_alv - PEEP) / R   passive emptying, time constant tau = R * C
```

Units: cmH2O, L, L/s. Healthy: R ≈ 5–10, C ≈ 0.05–0.08. Stiff (ARDS) lung: C ≈ 0.02.

## Run it

```
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python step1_demo.py
python -m lungtwin.dataset     # step 2: writes data/*.npz (~4 s)
python -m lungtwin.train       # step 3: trains MLP + LSTM, writes results.json (~3 min on a laptop CPU)
python step3_plots.py
python -m lungtwin.twin         # step 4: builds data_twin/*.npz (~15 s)
python -m lungtwin.train_twin   # step 4: trains MLP + hybrid, writes results_twin.json (~20 s)
python step4_demo.py
```
