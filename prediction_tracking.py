"""MLflow tracing untuk prediksi FastAPI, tanpa menyalin kredensial atau data pribadi.

Aktifkan hanya jika BAF_MLFLOW_ENABLED=1; nilai default: nonaktif.
MLflow menggunakan eksperimen terpisah dari historical model tracking.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "BAF Fraud Detection - API Predictions"
DEFAULT_TRACKING_URI = (Path(__file__).resolve().parent / "mlruns").as_uri()

# Simpan beberapa contoh fitur non-identitas untuk demonstrasi saja.
# Semua nama fitur tetap terlihat, tetapi nilai sensitif di-redact.
VISIBLE_FIELDS = frozenset({
    "source",
    "device_os",
    "foreign_request",
    "has_other_cards",
    "keep_alive_session",
    "phone_home_valid",
    "phone_mobile_valid",
})

_tracking_ready = False


def sanitize_request(features: Mapping[str, Any]) -> dict[str, Any]:
    """Hanya nilai fitur yang berada di allowlist boleh masuk trace."""
    return {
        "features": {
            name: value if name in VISIBLE_FIELDS and isinstance(value, (str, int, float, bool))
            else "[REDACTED]"
            for name, value in sorted(features.items())
        },
        "feature_count": len(features),
        "privacy": "sensitive_feature_values_redacted",
    }


def setup_prediction_tracking() -> bool:
    """Konfigurasi MLflow pada startup, gagal aman bila belum tersedia."""
    global _tracking_ready
    _tracking_ready = False
    if os.getenv("BAF_MLFLOW_ENABLED", "").strip().lower() not in {"1", "true", "yes"}:
        logger.info("MLflow prediction tracing nonaktif (set BAF_MLFLOW_ENABLED=1 untuk aktifkan).")
        return False

    try:
        import mlflow
        mlflow.set_tracking_uri(os.getenv("BAF_MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI)
        mlflow.set_experiment(EXPERIMENT_NAME)
        _tracking_ready = True
        logger.info("MLflow prediction tracing aktif pada eksperimen: %s", EXPERIMENT_NAME)
    except Exception:
        logger.exception("Gagal menginisialisasi MLflow; prediksi API tetap dapat berjalan.")
    return _tracking_ready


def record_prediction_trace(
    features: Mapping[str, Any],
    response: Mapping[str, Any],
    latency_ms: float,
) -> bool:
    """Rekam input tersamarkan dan output prediksi. Tak pernah simpan API key.

    Fungsi ini dipanggil setelah autentikasi dan prediksi sukses.
    Kegagalan MLflow tidak boleh menggagalkan permintaan /predict.
    """
    if not _tracking_ready:
        return False

    try:
        import mlflow
        with mlflow.start_span(name="POST /predict", span_type="CHAIN") as span:
            span.set_inputs(sanitize_request(features))
            span.set_outputs(dict(response))
            span.set_attributes({
                "http.route": "/predict",
                "http.method": "POST",
                "http.status_code": 200,
                "model.name": str(response.get("model_name", "")),
                "model.version": str(response.get("model_version", "")),
                "prediction.latency_ms": round(latency_ms, 3),
            })
        return True
    except Exception:
        logger.exception("MLflow trace gagal dicatat; response /predict tidak berubah.")
        return False
