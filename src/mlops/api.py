"""REST API for Wine classification."""

import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, FiniteFloat

from mlops.onnx_inference import ONNXPredictor

FeatureVector = Annotated[
    list[FiniteFloat],
    Field(min_length=13, max_length=13),
]


class PredictionRequest(BaseModel):
    """Features of a single wine sample."""

    features: FeatureVector


class BatchPredictionRequest(BaseModel):
    """Features of multiple wine samples."""

    features: Annotated[
        list[FeatureVector],
        Field(min_length=1, max_length=1024),
    ]


class PredictionResponse(BaseModel):
    """Classification result."""

    predicted_class: int
    probabilities: list[float]


class BatchPredictionResponse(BaseModel):
    """Batch classification results."""

    predictions: list[PredictionResponse]
    count: int


@asynccontextmanager
async def lifespan(
    app: FastAPI,
) -> AsyncGenerator[None, None]:
    """Load the model once during application startup."""
    model_path = Path(
        os.environ.get(
            "MODEL_PATH",
            "models/wine_classifier.onnx",
        )
    )

    app.state.predictor = ONNXPredictor(model_path)
    app.state.model_path = model_path

    yield


app = FastAPI(
    title="Wine Classification API",
    description=("Wine classification using ONNX Runtime."),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, str]:
    """Return service information."""
    return {
        "service": "Wine Classification API",
        "version": "1.0.0",
        "documentation": "/docs",
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "healthy"}


@app.get("/model/info")
def model_info(request: Request) -> dict[str, object]:
    """Return model metadata."""
    predictor: ONNXPredictor = request.app.state.predictor

    return {
        "model": "WineClassifier",
        "format": "ONNX",
        "input_features": 13,
        "output_classes": 3,
        "dynamic_batch": True,
        "providers": (predictor.session.get_providers()),
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    payload: PredictionRequest,
    request: Request,
) -> PredictionResponse:
    """Classify a single wine sample."""
    predictor: ONNXPredictor = request.app.state.predictor

    try:
        probabilities = predictor.predict_proba([payload.features])[0]

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return PredictionResponse(
        predicted_class=int(probabilities.argmax()),
        probabilities=probabilities.tolist(),
    )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
)
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
) -> BatchPredictionResponse:
    """Classify multiple wine samples."""
    predictor: ONNXPredictor = request.app.state.predictor

    try:
        probabilities = predictor.predict_proba(payload.features)

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    predictions = [
        PredictionResponse(
            predicted_class=int(row.argmax()),
            probabilities=row.tolist(),
        )
        for row in probabilities
    ]

    return BatchPredictionResponse(
        predictions=predictions,
        count=len(predictions),
    )
