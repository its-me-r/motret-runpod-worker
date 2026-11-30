FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/hf_cache
ENV YOLO_CONFIG_DIR=/app/yolo_cache
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Tanam bobot YOLOv8n + jina-clip-v2 + Qwen2.5-VL-3B-Instruct saat build agar cold start cepat
RUN mkdir -p /app/hf_cache /app/yolo_cache && \
    python3 -c "import torch, numpy as np; from PIL import Image; from ultralytics import YOLO; from transformers import AutoModel, AutoProcessor, Qwen2_5_VLForConditionalGeneration; y=YOLO('yolov8n.pt'); y.predict(np.zeros((320,320,3), dtype=np.uint8), verbose=False); c=AutoModel.from_pretrained('jinaai/jina-clip-v2', trust_remote_code=True); c.encode_text(['motor'], truncate_dim=1024); c.encode_image([Image.new('RGB',(320,320))], truncate_dim=1024); p=AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-3B-Instruct', min_pixels=196*28*28, max_pixels=512*512); m=Qwen2_5_VLForConditionalGeneration.from_pretrained('Qwen/Qwen2.5-VL-3B-Instruct', torch_dtype=torch.float16, low_cpu_mem_usage=True); print('BUILD_SMOKE_OK')"

COPY handler.py ./handler.py
COPY src/ ./src/

CMD ["python3", "-u", "handler.py"]
