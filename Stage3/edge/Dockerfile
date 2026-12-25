FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    HF_HOME=/app/Stage2/weights/hf \
    TORCH_HOME=/app/Stage2/weights/torch \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/mpl

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY Stage2/requirements.txt /app/Stage2/requirements.txt
RUN pip install --no-cache-dir -r /app/Stage2/requirements.txt onnxruntime

COPY Stage2 /app/Stage2
COPY Stage3/edge /app/Stage3/edge
COPY Stage3/sim /app/Stage3/sim

EXPOSE 8000
CMD ["uvicorn", "server:app", "--app-dir", "/app/Stage2/app", "--host", "0.0.0.0", "--port", "8000"]
