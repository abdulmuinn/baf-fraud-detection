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

## Tracing /predict: input dan output setiap request

File `prediction_tracking.py` adalah integrasi untuk tujuan tugas Pertemuan 12.
Perbedaan penting: **historical backfill** mencatat dua eksperimen masa lalu sebagai *runs*, sedangkan **online inference tracing** mencatat setiap request POST /predict berhasil dalam tab **Traces**.

- Menyimpan nama fitur, sebagian nilai fitur non-identitas dalam allowlist, dan mengganti nilai fitur lain dengan `[REDACTED]`. Ini bukan penyimpanan JSON input mentah.
- Menyimpan `fraud_score`, `is_fraud`, `threshold`, nama dan versi model, serta latensi request (ms).
- Tidak menyimpan `x-api-key` atau header autentikasi.
- Request yang ditolak (403/422) tidak menghasilkan trace prediksi sukses.
- Pencatatan nonaktif secara default; API tetap merespons jika koneksi MLflow gagal.
- Pencatatan bisa menambah latensi; evaluasi di VPS sebelum memakai pada trafik besar.

### Tes awal di Windows, tanpa mengubah VPS

Ambil branch terbaru lalu jalankan:

```cmd
git pull --ff-only origin feature/mlflow-historical-tracking
python -m unittest discover -s tests -p "test_*.py" -v
```

Pada CMD baru (API) setelah aktifkan `.venv`:

```cmd
set BAF_MLFLOW_ENABLED=1
set BAF_MLFLOW_TRACKING_URI=
set BAF_API_KEY=ISI_API_KEY_PRIBADI
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Perhatian: ganti `ISI_API_KEY_PRIBADI` dengan nilai lokal yang tidak dibagikan/di-commit. Jangan ubah VPS dulu.

Jalankan MLflow UI pada CMD terpisah dalam folder proyek:

```cmd
python -m mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Kirim POST `http://127.0.0.1:8000/predict` via Postman, header `x-api-key` dan body dari `contoh_request.json`. Setelah HTTP 200, buka MLflow, pilih eksperimen `BAF Fraud Detection - API Predictions`, tab `Traces`. Periksa request (fitur sensitif ter-redact) dan respons.

### Deploy ke SumoPod setelah tes lokal lolos

Di VPS Ubuntu dari terminal SSH:

```bash
cd ~/baf-fraud-detection
git fetch origin
git switch feature/mlflow-historical-tracking
python -m pip install -r requirements-mlflow.txt
python -m unittest discover -s tests -p "test_*.py" -v
```

**Jangan restart systemd bila unit tests gagal.** Pastikan tidak ada kredensial pada Git. API yang sebelumnya menggunakan `/etc/baf-api.env` tetap menggunakan file itu, bukan nilai API key yang di-commit.

Jalankan MLflow server hanya pada localhost VPS:

```bash
python -m mlflow server --backend-store-uri sqlite:////home/ubuntu/baf-fraud-detection/mlflow.db --default-artifact-root /home/ubuntu/baf-fraud-detection/mlartifacts --host 127.0.0.1 --port 5000
```

Ini dijalankan sebagai proses sementara untuk menguji. Untuk layanan permanen, buat unit systemd terpisah bagi MLflow server dengan user non-root. Atur env `BAF_MLFLOW_ENABLED=1` dan `BAF_MLFLOW_TRACKING_URI=http://127.0.0.1:5000` di `/etc/baf-api.env` (pakai editor dengan sudo), lalu restart `baf-api` dan cek `sudo systemctl status baf-api --no-pager`. Jangan mengubah `BAF_API_KEY` atau Nginx `/predict`.

Untuk melihat UI dari laptop tanpa membuka port 5000 ke internet, buat SSH tunnel di Windows:

```cmd
ssh -L 5001:127.0.0.1:5000 ubuntu@43.129.53.240
```

Buka `http://127.0.0.1:5001`. Port 5000 tetap tertutup bagi publik. **Jangan expose MLflow UI tanpa autentikasi** karena data trace bisa sensitif. Untuk akses dosen langsung melalui URL publik perlu autentikasi dan TLS pada reverse proxy/layanan terpisah; lakukan sesudah validasi lokal dan VPS. Alternatif sementara: sertakan screenshot tab Traces di laporan RISE.

### Rollback aman

Jika API gagal sesudah deploy, matikan integrasi tanpa menghapus model: ubah `BAF_MLFLOW_ENABLED=0` di `/etc/baf-api.env`, lalu `sudo systemctl restart baf-api`. Jika perlu, kembalikan ke branch sebelumnya secara terencana. Tidak ada modifikasi file model/threshold.
