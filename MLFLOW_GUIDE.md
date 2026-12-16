# MLflow Tracking — BAF Kasus A

Integrasi MLflow ini mencatat **hasil eksperimen yang sudah ada** dari `reports/model_comparison_dev.csv` dan `reports/metrics.json`. Tidak melakukan training ulang, tidak mengubah threshold, dan tidak memodifikasi API FastAPI di VPS.

## Menjalankan di laptop (Windows CMD)

Dari direktori proyek dan virtual environment yang sudah aktif:

```cmd
python -m pip install -r requirements-mlflow.txt
python mlflow_tracking.py
python -m mlflow ui --backend-store-uri ./mlruns --port 5000
```

Buka `http://127.0.0.1:5000`. Pilih eksperimen **BAF Fraud Detection - Kasus A**. Muncul dua run historis, masing-masing untuk Logistic Regression dan HistGradientBoosting. Run model terpilih menyertakan metrik final dan artifact dari `reports/` serta `models/` jika tersedia.

**Penting:** Run ini adalah *historical backfill*, bukan rekaman training langsung. TPR dan FPR development dipakai untuk pemilihan model/threshold; metrik final bulan 3 hanya untuk evaluasi, bukan tuning. FPR final yang tercatat (8,72%) melampaui batas 5%.

## Menjalankan test

```cmd
python -m unittest discover -s tests -p "test_*.py" -v
```

Jangan commit folder `mlruns/` ke GitHub. Jika script dijalankan berulang, setiap eksekusi membuat run historis baru. Jangan mengekspos MLflow UI tanpa autentikasi ke internet.
