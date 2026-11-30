FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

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

# Tanam & uji seluruh pipeline YOLOv8n + jinaai/jina-clip-v2 saat build time
RUN mkdir -p /app/hf_cache /app/yolo_cache && \
    python3 -c "import numpy as np; from PIL import Image; from ultralytics import YOLO; from transformers import AutoModel; y=YOLO('yolov8n.pt'); y.predict(np.zeros((320,320,3), dtype=np.uint8), verbose=False); m=AutoModel.from_pretrained('jinaai/jina-clip-v2', trust_remote_code=True); m.encode_text(['motor'], truncate_dim=1024); m.encode_image([Image.new('RGB',(320,320))], truncate_dim=1024); print('BUILD_SMOKE_OK')"

COPY handler.py ./handler.py
COPY src/ ./src/

CMD ["python3", "-u", "handler.py"]
