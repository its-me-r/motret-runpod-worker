FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-runtime-ubuntu22.04

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/hf_cache
ENV YOLO_CONFIG_DIR=/app/yolo_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Tanam bobot YOLOv8n & jinaai/jina-clip-v2 ke image agar cold-start cepat tanpa download ulang
RUN mkdir -p /app/hf_cache /app/yolo_cache && \
    python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" && \
    python3 -c "from transformers import AutoModel; AutoModel.from_pretrained('jinaai/jina-clip-v2', trust_remote_code=True)"

COPY src/ /app/src/
COPY handler.py /app/handler.py

CMD ["python3", "-u", "/app/src/handler.py"]
