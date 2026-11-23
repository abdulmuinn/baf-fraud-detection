# Hasil Aktual — BAF Base (bulan 0–3)

Model terbaik pada bulan 2: **HistGradientBoosting**.

Threshold ditetapkan pada bulan 2: **0.743412**.

| Evaluasi | TPR | FPR | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|
| Development (bulan 2) | 53.51% | 4.99% | 641 | 6776 | 557 | 129005 |
| Final (bulan 3) | 68.89% | 8.72% | 959 | 13045 | 433 | 136499 |

Batas FPR <= 5% pada data final: **MELAMPAUI**.

Data final tidak dipakai untuk tuning.

Reload test: PASS (probabilities and decisions identical).
