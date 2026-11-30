"""Entrypoint root worker — meneruskan langsung ke src/handler.py agar tidak ada duplikasi kode."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import runpod
from src.handler import handler

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
