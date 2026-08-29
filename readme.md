# Early Sepsis Prediction from ICU Time-Series

Predicting sepsis onset from hourly ICU vital signs and lab measurements
(PhysioNet 2019 Challenge). The focus is not only on building a predictor,
but on testing whether it **generalizes across hospitals** — the central
challenge for deploying clinical AI safely.

## The problem
Sepsis is rare and life-threatening: only **8.7% of patients** and **~2% of
patient-hours** are labelled septic. This heavy class imbalance makes accuracy
meaningless (a "never sepsis" model scores 98%), so I evaluate with **AUPRC**
(area under the precision-recall curve).

## Approach
- Loaded 5,000 patients (~195k patient-hours) per hospital from raw `.psv` files.
- **Patient-level train/test split** (GroupShuffleSplit) — no patient in both
  sets, avoiding data leakage.
- **LightGBM** with `scale_pos_weight` to handle the imbalance.
- Temporal features: 6-hour rolling means and hour-to-hour differences on the
  reliably-measured vital signs.
- **Cross-hospital test:** train on hospital A, evaluate on a held-out set of A
  *and* on hospital B (unseen site).

## Results
| Test set | AUPRC | AUROC |
|----------|-------|-------|
| Hospital A (same site) | 0.071 | 0.733 |
| Hospital B (other site) | 0.047 | 0.667 |

Base rate ≈ 0.02, so the model is ~3× better than chance on its own site.

**Key finding — the model does not transfer.** Moving to an unseen hospital
drops AUPRC by ~34%. Part of this is explained by *dataset shift*: sepsis
prevalence differs between sites (A: 2.2%, B: 1.4%), so a model calibrated on
one site is miscalibrated on the other. This illustrates why a model that looks
strong in-house can be unreliable when deployed elsewhere.

**On features:** temporal features didn't raise overall AUPRC, but the model
relies heavily on 6-hour rolling means of vitals — it favors smoothed recent
trends over raw values. Top predictors (age, ICU length-of-stay, mean heart
rate / temperature / respiration) are clinically sensible sepsis markers.

## Files
- `sepsis_final.py` — full pipeline: loading, features, baseline, A→B test, figures
- `sepsis_figure.png` — feature importance + cross-hospital PR curves

## Data
PhysioNet 2019 Challenge (training sets A and B). Not included in the repo due
to size; download from https://physionet.org/content/challenge-2019/1.0.0/

## Next steps
- Sequential model (GRU/LSTM) to capture full patient trajectories.
- Domain adaptation / recalibration to close the cross-hospital gap.