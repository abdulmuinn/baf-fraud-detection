# Tambahan evaluasi ROC pada FPR 5% — BAF Base (bulan 0–3)

Model: **HistGradientBoosting**. Threshold operasional: **0.743412**, dipilih di development bulan 2 dan **tidak diubah** pada bulan 3.

| Jenis evaluasi | Development (bulan 2) | Final (bulan 3) |
|---|---:|---:|
| TPR operasional (threshold tetap) | 53.51% | 68.89% |
| FPR operasional (threshold tetap) | 4.99% | 8.72% |
| TPR@FPR 5% — interpolasi ROC (diagnostik) | 53.51% | 56.75% |
| TPR terbaik dengan FPR ≤5% — titik empiris ROC (diagnostik) | 53.51% | 56.75% |
| ROC-AUC | 0.8856 | 0.9114 |

**Status batas FPR 5% pada final dengan threshold operasional tetap: MELAMPAUI.**

**Penting:** Dua baris TPR ROC merupakan analisis kemampuan diskriminasi secara retrospektif, bukan performa operasional pada threshold yang sudah dibekukan. Khusus bulan 3, jangan menggunakan hasil ROC tersebut untuk memilih threshold baru dan kemudian mengklaim lolos validasi independen. Tidak ada training atau tuning ulang dalam skrip ini.
