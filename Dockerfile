FROM vllm/vllm-openai:v0.9.1

# Kosongkan entrypoint bawaan image OpenAI server agar CMD handler.py berjalan
ENTRYPOINT []

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/hf_cache
ENV YOLO_CONFIG_DIR=/app/yolo_cache
ENV VLLM_USE_V1=0
ENV TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Tanam bobot YOLOv8n + Qwen2.5-VL-3B-Instruct-AWQ saat build agar cold start cepat
RUN mkdir -p /app/hf_cache /app/yolo_cache && \
    python3 -c "import numpy as np; from ultralytics import YOLO; from huggingface_hub import snapshot_download; from transformers import AutoProcessor; y=YOLO('yolov8n.pt'); y.predict(np.zeros((320,320,3), dtype=np.uint8), verbose=False); snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct-AWQ'); AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-3B-Instruct-AWQ', min_pixels=196*28*28, max_pixels=448*448); print('BUILD_SMOKE_OK')"

COPY handler.py ./handler.py
COPY src/ ./src/

CMD ["python3", "-u", "handler.py"]
