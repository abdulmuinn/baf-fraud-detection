# Bank Account Fraud Detection — Kasus A

## Project Overview
Proyek ini bertujuan mendeteksi pengajuan pembukaan rekening bank yang berpotensi fraud menggunakan Machine Learning. Target evaluasinya adalah menangkap sebanyak mungkin fraud dengan batas False Positive Rate (FPR) maksimal 5%.

## Dataset
Menggunakan **Bank Account Fraud (BAF) — Base** dari [Feedzai](https://github.com/feedzai/bank-account-fraud), yang tersedia melalui [Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022).

- Total data setelah filter bulan 0–3: 547.975 baris
- Target: `fraud_bool` (0 = jujur, 1 = fraud)
- Training: bulan 0–1
- Development: bulan 2
- Final evaluation: bulan 3

## Approach
Data diperiksa untuk mendeteksi nilai kosong, duplikasi, sentinel `-1`, dan potensi data leakage. Model yang dibandingkan adalah Logistic Regression dan HistGradientBoosting, menggunakan preprocessing dalam Scikit-learn Pipeline.

Model dan threshold dipilih berdasarkan TPR tertinggi dengan FPR maksimal 5% pada development set. Threshold kemudian dibekukan sebelum evaluasi final.

## Results

| Metrik | Development | Final |
|---|---:|---:|
| TPR operasional | 53,51% | 68,89% |
| FPR operasional | 4,99% | 8,72% |
| TPR@FPR 5% (ROC) | 53,51% | 56,75% |
| ROC-AUC | 0,8856 | 0,9114 |

**Model terpilih:** HistGradientBoosting

**Threshold:** 0,743412

**Catatan:** FPR operasional final sebesar 8,72% melebihi batas 5%. TPR@FPR 5% final sebesar 56,75% merupakan analisis ROC retrospektif, bukan performa operasional threshold yang dibekukan. Threshold tidak diubah menggunakan data final.

## How to Run
Gunakan Python 3.13 dan virtual environment (`venv`). Letakkan dataset pada `data/Base.csv`, instal dependency dari `requirements.txt`, lalu jalankan `python train.py` melalui CMD.

Untuk analisis ROC tambahan, jalankan `python evaluasi_roc_tanpa_retrain.py`. Notebook `Kasus_A_BAF.ipynb` juga dapat dijalankan melalui VS Code.

## Model Artifact & Limitations
Model tersimpan di `models/baf_model.joblib`, dan pengujian reload menghasilkan prediksi identik. Laporan berada di folder `reports/`. Dua unit test telah lulus.

Keterbatasan utama mencakup data sintetis, periode observasi terbatas, dan ketidakstabilan FPR operasional antarbulan.

## Model Deployment — FastAPI

Model HistGradientBoosting yang sudah dilatih disimpan
dalam format `.joblib` dan digunakan melalui FastAPI.

API menyediakan dua endpoint:

- `GET /health`: Memeriksa status server dan model.
- `POST /predict`: Menerima 29 fitur pengajuan rekening
  dan menghasilkan prediksi risiko fraud.

### Menjalankan API

Aktifkan virtual environment, lalu jalankan di CMD:

```cmd
set "BAF_API_KEY=ISI_KUNCI_LOKAL"
python -m uvicorn main:app --reload
```

Ganti `ISI_KUNCI_LOKAL` dengan API key untuk pengujian.
Jangan menyimpan kunci asli di GitHub.

Dokumentasi Swagger:
http://127.0.0.1:8000/docs

### Format Request

Method: POST

Endpoint: http://127.0.0.1:8000/predict

Header:
- `Content-Type: application/json`
- `x-api-key: <API_KEY>`

Body menggunakan format JSON:

```json
{
  "features": {
    "...": "29 fitur sesuai model"
  }
}
```

Contoh lengkap tersedia dalam Postman Collection.

### Format Response

API mengembalikan:
- `model_name`: Nama model ML
- `model_version`: Identitas versi model
- `fraud_score`: Skor prediksi fraud
- `is_fraud`: Keputusan fraud atau bukan
- `threshold`: Batas keputusan model

### Hasil Pengujian

| Pengujian | HTTP Status |
|---|---|
| Health Check | 200 OK |
| Prediksi dengan API Key benar | 200 OK |
| API Key salah | 403 Forbidden |
| Tanpa API Key | 403 Forbidden |
| Fitur tidak lengkap | 422 Unprocessable Content |

Pengujian dilakukan menggunakan Swagger dan Postman.

API masih dijalankan secara lokal dan belum
dipublikasikan ke server produksi.

### Postman Collection

File `BAF_Fraud_Detection.postman_collection.json`
berisi lima skenario pengujian.

Import file tersebut ke Postman dan atur variabel
`baf_api_key` secara lokal sebelum menjalankan request.
