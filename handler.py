"""Root entrypoint wrapper for RunPod Serverless scanners."""
import runpod
from src.handler import handler

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
