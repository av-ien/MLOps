FROM python:3.12-slim

LABEL org.opencontainers.image.title="Wine Classification API"
LABEL org.opencontainers.image.description="ONNX Runtime inference service"
LABEL org.opencontainers.image.version="1.0.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MODEL_PATH=/app/models/wine_classifier.onnx

WORKDIR /app

COPY requirements-inference.txt .

RUN pip install --no-cache-dir -r requirements-inference.txt

RUN groupadd --system appgroup && \
    useradd --system --gid appgroup --create-home appuser

COPY src/mlops/__init__.py \
     src/mlops/api.py \
     src/mlops/config.py \
     src/mlops/validation.py \
     src/mlops/onnx_inference.py \
     /app/src/mlops/

COPY models/wine_classifier.onnx /app/models/wine_classifier.onnx

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).close()" || exit 1

CMD ["uvicorn", "mlops.api:app", "--host", "0.0.0.0", "--port", "8000"]
