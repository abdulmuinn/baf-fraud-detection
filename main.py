from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
import hashlib
import math
import time

from prediction_tracking import setup_prediction_tracking, record_prediction_trace

import joblib
import pandas as pd
import os
import secrets
from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel


MODEL_PATH = Path(__file__).resolve().parent / "models" / "baf_model.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.artifact = joblib.load(MODEL_PATH)
    app.state.version = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()[:12]
    setup_prediction_tracking()
    yield


app = FastAPI(
    title="BAF Fraud Detection API",
    version="1.0.0",
    lifespan=lifespan
)

api_key_header = APIKeyHeader(
    name="x-api-key",
    auto_error=False
)


def verify_api_key(
    api_key: str | None = Security(api_key_header)
):
    expected_key = os.getenv("BAF_API_KEY")

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="API key server belum dikonfigurasi"
        )

    if not api_key or not secrets.compare_digest(
        api_key, expected_key
    ):
        raise HTTPException(
            status_code=403,
            detail="API key tidak valid atau tidak tersedia"
        )

class PredictionRequest(BaseModel):
    features: dict[str, Any]


@app.get("/health")
def health_check():
    artifact = app.state.artifact

    return {
        "status": "ok",
        "model": artifact["selected_model"],
        "jumlah_fitur": len(artifact["feature_columns"]),
        "threshold": artifact["threshold"]
    }


@app.post(
    "/predict",
    dependencies=[Depends(verify_api_key)]
)
def predict(request: PredictionRequest):
    started_at = time.perf_counter()
    artifact = app.state.artifact

    expected = artifact["feature_columns"]
    numeric = artifact["numeric_columns"]
    categorical = artifact["categorical_columns"]
    features = request.features

    # Pastikan semua fitur wajib tersedia
    missing = sorted(set(expected) - set(features))
    extra = sorted(set(features) - set(expected))

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "missing_features": missing,
                "unknown_features": extra
            }
        )

    # Periksa tipe data
    for name in numeric:
        value = features[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise HTTPException(
                status_code=422,
                detail=f"{name} harus angka yang valid"
            )

    for name in categorical:
        if not isinstance(features[name], str):
            raise HTTPException(
                status_code=422,
                detail=f"{name} harus teks"
            )

    # Susun 29 fitur dengan urutan yang benar
    input_df = pd.DataFrame(
        [features],
        columns=expected
    )

    # Gunakan model yang sudah dilatih
    score = float(
        artifact["pipeline"].predict_proba(input_df)[0, 1]
    )

    threshold = float(artifact["threshold"])

    response = {
        "model_name": artifact["selected_model"],
        "model_version": app.state.version,
        "fraud_score": score,
        "is_fraud": bool(score >= threshold),
        "threshold": threshold
    }
    record_prediction_trace(features, response, (time.perf_counter() - started_at) * 1000)
    return response
