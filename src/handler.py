"""
RunPod Serverless Handler untuk MOTRET.IN (vLLM + AWQ Mode, Tanpa CLIP)
- YOLOv8n memotong crop ketat pengendara & motor paling depan (membuang 80% latar sawah/jalan)
- vLLM + Qwen/Qwen2.5-VL-3B-Instruct-AWQ (4-bit float16, Continuous Batching) mengekstrak JSON atribut:
  warna_motor, warna_helm_depan, warna_jaket_depan, plat_nomor
"""

import base64
import io
import json
import os
import re
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

# vLLM memory pool/CUDA graph bisa konflik dengan expandable_segments
os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
os.environ.setdefault("VLLM_USE_V1", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
import runpod
import torch
from PIL import Image, ImageEnhance
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor
from ultralytics import YOLO
from vllm import LLM, SamplingParams

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VLM_MODEL_ID = os.environ.get("VLM_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct-AWQ")
MIN_PIXELS = 196 * 28 * 28
MAX_PIXELS = 448 * 448
VLM_GPU_UTIL = float(os.environ.get("VLM_GPU_UTIL", "0.80"))
VLM_MAX_MODEL_LEN = int(os.environ.get("VLM_MAX_MODEL_LEN", "2048"))
VLM_MAX_NUM_SEQS = int(os.environ.get("VLM_MAX_NUM_SEQS", "48"))
VLM_ENFORCE_EAGER = os.environ.get("VLM_ENFORCE_EAGER", "0") == "1"
VLM_PREFIX_CACHE = os.environ.get("VLLM_PREFIX_CACHE", "0") == "1"

VRAM_GB = (
    torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if DEVICE == "cuda"
    else 0.0
)

HTTP_SESSION = requests.Session()
HTTP_ADAPTER = HTTPAdapter(pool_connections=32, pool_maxsize=32)
HTTP_SESSION.mount("https://", HTTP_ADAPTER)
HTTP_SESSION.mount("http://", HTTP_ADAPTER)

print(
    f"[INIT] Loading YOLOv8n + vLLM ({VLM_MODEL_ID}, awq, float16) on {DEVICE} "
    f"({VRAM_GB:.1f}GB VRAM, util={VLM_GPU_UTIL}, max_len={VLM_MAX_MODEL_LEN}, max_seqs={VLM_MAX_NUM_SEQS}, eager={VLM_ENFORCE_EAGER})...",
    flush=True,
)
try:
    yolo_model = YOLO("yolov8n.pt")
    # Warmup konteks CUDA YOLO sebelum vLLM menghitung sisa VRAM untuk KV cache
    yolo_model.predict(np.zeros((320, 320, 3), dtype=np.uint8), verbose=False)

    vlm_processor = AutoProcessor.from_pretrained(
        VLM_MODEL_ID,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
    )

    vlm_llm = LLM(
        model=VLM_MODEL_ID,
        quantization="awq",
        dtype="float16",
        max_model_len=VLM_MAX_MODEL_LEN,
        max_num_seqs=VLM_MAX_NUM_SEQS,
        gpu_memory_utilization=VLM_GPU_UTIL,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs={
            "min_pixels": MIN_PIXELS,
            "max_pixels": MAX_PIXELS,
        },
        enable_prefix_caching=VLM_PREFIX_CACHE,
        enforce_eager=VLM_ENFORCE_EAGER,
    )
    VLM_SAMPLING_PARAMS = SamplingParams(
        temperature=0.0,
        max_tokens=80,
    )
    print("[INIT] All models (YOLOv8n + vLLM AWQ) loaded successfully.", flush=True)
except Exception:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)


COLOR_SYNONYMS: List[Tuple[Tuple[str, ...], str]] = [
    (("pink", "magenta", "fanta"), "Pink / Magenta"),
    (("cyan", "tosca", "toska", "turquoise", "biru muda"), "Cyan / Tosca"),
    (("emas", "gold", "kuning emas"), "Emas / Gold"),
    (("abu", "silver", "grey", "gray", "perak", "chrome", "titanium"), "Abu-abu / Silver"),
    (("hitam", "black", "doff", "gelap"), "Hitam"),
    (("putih", "white", "mutiara"), "Putih"),
    (("merah", "red", "maroon"), "Merah"),
    (("biru", "blue", "navy", "dongker"), "Biru"),
    (("hijau", "green", "stabilo"), "Hijau"),
    (("kuning", "yellow"), "Kuning"),
    (("orange", "oranye", "jingga"), "Orange"),
    (("cokelat", "coklat", "brown", "tan", "khaki"), "Cokelat"),
    (("ungu", "purple", "violet"), "Ungu"),
]

INVALID_TEXT_VALUES = {
    "", "-", "none", "null", "n/a", "na", "unknown", "kosong",
    "tidak ada", "tidak terlihat", "tidak jelas", "tidak pakai", "belum jelas",
}

VLM_PROMPT = (
    "Analisis HANYA 1 pengendara motor PALING DEPAN dan terdekat (abaikan motor buram/belakang).\n"
    "Jawab HANYA 1 JSON valid (tanpa markdown atau teks lain) dengan kunci persis:\n"
    '{"warna_motor":"","warna_helm_depan":"","warna_jaket_depan":"","plat_nomor":""}\n'
    "Daftar warna baku: Hitam, Putih, Merah, Biru, Hijau, Kuning, Abu-abu / Silver, Orange, Cokelat, Ungu, Cyan / Tosca, Pink / Magenta, Emas / Gold.\n"
    "Aturan KETAT:\n"
    "- warna_motor: lihat HANYA 1 warna PALING DOMINAN pada cat bodi/fairing/tangki/sayap depan motor (JANGAN tulis warna stiker/strip tipis, ban, velg/pelek, jok hitam, kaca spion, atau aspal).\n"
    "- warna_helm_depan: tulis HANYA 1 warna PALING DOMINAN pada batok/cangkang helm rider terdepan (abaikan visor, wajah, & motif tipis).\n"
    "- warna_jaket_depan: tulis HANYA 1 warna PALING DOMINAN pada badan utama jaket/baju/jersey rider terdepan (abaikan garis lengan/logo tipis).\n"
    "- plat_nomor: huruf dan angka plat depan motor bila terbaca jelas (contoh: Z 3084 JU), kosong jika tidak terlihat/buram."
)

# Template teks identik untuk seluruh crop 1-gambar sehingga tidak perlu dirender berulang
_TEMPLATE_MESSAGES = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": None},
            {"type": "text", "text": VLM_PROMPT},
        ],
    }
]
VLM_CHAT_PROMPT = vlm_processor.apply_chat_template(
    _TEMPLATE_MESSAGES, tokenize=False, add_generation_prompt=True
)


def normalize_colors(raw: Any, max_colors: int = 1) -> str:
    """Normalisasi warna dominan dari VLM menjadi label kanonik."""
    txt = str(raw or "").strip()
    low = txt.lower()
    if low in INVALID_TEXT_VALUES:
        return ""

    parts = re.split(r"[,/&+;]+|\bdan\b", low)
    found: List[str] = []
    for part in parts:
        p = part.strip()
        if not p or p in INVALID_TEXT_VALUES:
            continue
        for keywords, canonical in COLOR_SYNONYMS:
            if any(kw in p for kw in keywords):
                if canonical not in found:
                    found.append(canonical)
                break
        if len(found) >= max_colors:
            break

    if not found:
        for keywords, canonical in COLOR_SYNONYMS:
            if any(kw in low for kw in keywords) and canonical not in found:
                found.append(canonical)
                if len(found) >= max_colors:
                    break

    return ", ".join(found[:max_colors])


def normalize_plate(raw: Any) -> str:
    txt = str(raw or "").strip()
    low = txt.lower()
    if low in INVALID_TEXT_VALUES or "tidak" in low or "blur" in low or "unknown" in low:
        return ""
    cleaned = re.sub(r"[^A-Z0-9 ]", "", txt.upper())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    compact = cleaned.replace(" ", "")
    if len(compact) < 3 or len(compact) > 11 or not any(ch.isdigit() for ch in compact):
        return ""
    return cleaned


def _blur_secondary_motors(
    rgb_full: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    motors: List[Dict[str, Any]],
    main_motor: Dict[str, Any],
    rider_box: Optional[Tuple[float, float, float, float]],
) -> np.ndarray:
    """Blur & gelapkan motor sekunder di luar kotak rider+motor depan agar VLM tidak terkecoh."""
    cx1, cy1, cx2, cy2 = crop_box
    crop_arr = rgb_full[cy1:cy2, cx1:cx2].copy()
    ch, cw = crop_arr.shape[:2]
    if ch < 16 or cw < 16 or len(motors) <= 1:
        return crop_arr

    mx1, my1, mx2, my2 = main_motor["box"]
    protect = np.zeros((ch, cw), dtype=bool)
    px1_m = max(0, int(mx1 - cx1))
    py1_m = max(0, int(my1 - cy1))
    px2_m = min(cw, int(mx2 - cx1))
    py2_m = min(ch, int(my2 - cy1))
    protect[py1_m:py2_m, px1_m:px2_m] = True

    if rider_box is not None:
        rx1, ry1, rx2, ry2 = rider_box
        protect[
            max(0, int(ry1 - cy1)):min(ch, int(ry2 - cy1)),
            max(0, int(rx1 - cx1)):min(cw, int(rx2 - cx1)),
        ] = True

    mask = np.zeros((ch, cw), dtype=bool)
    for m in motors:
        if m is main_motor:
            continue
        bx1, by1, bx2, by2 = m["box"]
        ix1 = max(0, int(bx1 - cx1))
        iy1 = max(0, int(by1 - cy1))
        ix2 = min(cw, int(bx2 - cx1))
        iy2 = min(ch, int(by2 - cy1))
        if ix2 > ix1 and iy2 > iy1:
            mask[iy1:iy2, ix1:ix2] = True

    blur_region = mask & (~protect)
    if np.any(blur_region):
        blurred = cv2.GaussianBlur(crop_arr, (31, 31), 0)
        darkened = (blurred.astype(np.float32) * 0.42).astype(np.uint8)
        crop_arr[blur_region] = darkened[blur_region]
    return crop_arr


def prepare_vlm_crop(crop_img: Image.Image) -> Image.Image:
    """Angkat sedikit bayangan gelap agar biru tua/merah gelap tidak jatuh jadi hitam di VLM."""
    arr = np.asarray(crop_img)
    luma_med = float(np.median(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)))
    if luma_med < 86.0:
        brightened = ImageEnhance.Brightness(crop_img).enhance(1.25)
        return ImageEnhance.Contrast(brightened).enhance(1.06)
    return crop_img


def _build_crop_from_yolo(pil_img: Image.Image, rgb: np.ndarray, res: Any) -> Image.Image:
    """Potong crop ketat rider + motor paling depan & blur motor belakang untuk akurasi warna."""
    h, w = rgb.shape[:2]

    motors: List[Dict[str, Any]] = []
    persons: List[Dict[str, Any]] = []
    if res.boxes is not None:
        for b in res.boxes:
            cls_id = int(b.cls[0])
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            area = max(1.0, (x2 - x1) * (y2 - y1))
            item = {"box": (x1, y1, x2, y2), "area": area, "y2": y2}
            if cls_id == 3:
                motors.append(item)
            elif cls_id == 0:
                persons.append(item)

    crop_box: Optional[Tuple[int, int, int, int]] = None
    main_motor_obj: Optional[Dict[str, Any]] = None
    rider_box_sel: Optional[Tuple[float, float, float, float]] = None

    if motors:
        main_motor_obj = max(motors, key=lambda m: (m["area"] * 0.65) + (m["y2"] * w * 0.35))
        mx1, my1, mx2, my2 = main_motor_obj["box"]
        ux1, uy1, ux2, uy2 = mx1, my1, mx2, my2

        if persons:
            def overlap_score(p: Dict[str, Any]) -> float:
                px1, py1, px2, py2 = p["box"]
                ix1, iy1 = max(mx1, px1), max(my1 - (my2 - my1) * 0.35, py1)
                ix2, iy2 = min(mx2, px2), min(my2, py2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                return inter + (p["area"] * 0.25)

            rider = max(persons, key=overlap_score)
            px1, py1, px2, py2 = rider["box"]
            if max(mx1, px1) <= min(mx2, px2) + (mx2 - mx1) * 0.25:
                rider_box_sel = (px1, py1, px2, py2)
                ux1 = min(ux1, px1)
                uy1 = min(uy1, py1)
                ux2 = max(ux2, px2)
                uy2 = max(uy2, py2)
            else:
                uy1 = max(0.0, my1 - (my2 - my1) * 0.35)
        else:
            uy1 = max(0.0, my1 - (my2 - my1) * 0.35)

        bw = max(1.0, ux2 - ux1)
        bh = max(1.0, uy2 - uy1)
        pad_x = bw * 0.08
        pad_y = bh * 0.08
        crop_box = (
            max(0, int(ux1 - pad_x)),
            max(0, int(uy1 - pad_y)),
            min(w, int(ux2 + pad_x)),
            min(h, int(uy2 + pad_y)),
        )
    elif persons:
        main_person = max(persons, key=lambda p: (p["area"] * 0.65) + (p["y2"] * w * 0.35))
        px1, py1, px2, py2 = main_person["box"]
        bw = max(1.0, px2 - px1)
        bh = max(1.0, py2 - py1)
        crop_box = (
            max(0, int(px1 - bw * 0.15)),
            max(0, int(py1 - bh * 0.08)),
            min(w, int(px2 + bw * 0.15)),
            min(h, int(py2 + bh * 0.35)),
        )

    if crop_box and (crop_box[2] - crop_box[0] >= 32) and (crop_box[3] - crop_box[1] >= 32):
        if main_motor_obj is not None:
            masked_arr = _blur_secondary_motors(rgb, crop_box, motors, main_motor_obj, rider_box_sel)
            cropped = Image.fromarray(masked_arr)
        else:
            cropped = pil_img.crop(crop_box)
    else:
        cropped = pil_img.copy()

    cropped.thumbnail((480, 480))
    return cropped


def detect_and_crop_subjects_batch(pil_images: List[Image.Image]) -> List[Image.Image]:
    if not pil_images:
        return []
    rgb_list = [np.array(img) for img in pil_images]
    try:
        yolo_results = yolo_model.predict(
            rgb_list,
            classes=[0, 3],
            conf=0.28,
            batch=min(len(rgb_list), 24),
            verbose=False,
        )
    except Exception:
        yolo_results = [
            yolo_model.predict(rgb, classes=[0, 3], conf=0.28, verbose=False)[0]
            for rgb in rgb_list
        ]
    return [
        _build_crop_from_yolo(pil_img, rgb, res)
        for pil_img, rgb, res in zip(pil_images, rgb_list, yolo_results)
    ]


def _default_attrs() -> Dict[str, str]:
    return {
        "tipe_motor": "",
        "warna_motor": "",
        "warna_helm_depan": "",
        "warna_jaket_depan": "",
        "plat_nomor": "",
    }


def parse_vlm_json(text: str) -> Dict[str, str]:
    default_attrs = _default_attrs()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return default_attrs
    try:
        data = json.loads(match.group(0))
        if not isinstance(data, dict):
            return default_attrs
        return {
            "tipe_motor": "",
            "warna_motor": normalize_colors(data.get("warna_motor", ""), 1),
            "warna_helm_depan": normalize_colors(data.get("warna_helm_depan", ""), 1),
            "warna_jaket_depan": normalize_colors(data.get("warna_jaket_depan", ""), 1),
            "plat_nomor": normalize_plate(data.get("plat_nomor", "")),
        }
    except Exception:
        return default_attrs


def _build_vlm_input(crop: Image.Image) -> Dict[str, Any]:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": crop,
                    "min_pixels": MIN_PIXELS,
                    "max_pixels": MAX_PIXELS,
                },
                {"type": "text", "text": VLM_PROMPT},
            ],
        }
    ]
    image_inputs, _ = process_vision_info(messages)
    mm_data: Dict[str, Any] = {}
    if image_inputs:
        mm_data["image"] = image_inputs
    else:
        mm_data["image"] = [crop]
    return {
        "prompt": VLM_CHAT_PROMPT,
        "multi_modal_data": mm_data,
    }


def extract_vlm_attributes_batch(crops: List[Image.Image]) -> List[Dict[str, str]]:
    if not crops:
        return []

    llm_inputs = [_build_vlm_input(crop) for crop in crops]
    try:
        outputs = vlm_llm.generate(
            llm_inputs,
            sampling_params=VLM_SAMPLING_PARAMS,
            use_tqdm=False,
        )
        return [
            parse_vlm_json(out.outputs[0].text if out.outputs else "")
            for out in outputs
        ]
    except Exception as e:
        print(f"[VLM WARN] Batch vLLM failed ({e}), retrying 1-by-1...", flush=True)
        results: List[Dict[str, str]] = []
        for item_inp in llm_inputs:
            try:
                single_out = vlm_llm.generate(
                    [item_inp],
                    sampling_params=VLM_SAMPLING_PARAMS,
                    use_tqdm=False,
                )
                txt = single_out[0].outputs[0].text if (single_out and single_out[0].outputs) else ""
                results.append(parse_vlm_json(txt))
            except Exception as single_err:
                print(f"[VLM WARN] Single crop failed: {single_err}", flush=True)
                results.append(_default_attrs())
        return results


def extract_attrs_batch(pil_images: List[Image.Image]) -> List[Dict[str, Any]]:
    if not pil_images:
        return []

    subject_crops = detect_and_crop_subjects_batch(pil_images)
    vlm_crops = [prepare_vlm_crop(c) for c in subject_crops]
    vlm_tags = extract_vlm_attributes_batch(vlm_crops)

    return [{"vision_tags": tags} for tags in vlm_tags]


def load_image_from_url(url: str, headers: Dict[str, str]) -> Optional[Image.Image]:
    if not url:
        return None
    try:
        r = HTTP_SESSION.get(url, headers=headers, timeout=20)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        img.thumbnail((1024, 1024))
        return img
    except Exception:
        return None


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    inp = job.get("input", {}) or {}
    mode = str(inp.get("mode", "index_batch"))

    if mode == "analyze_query":
        query_type = str(inp.get("query_type", "text"))
        if query_type == "image":
            b64 = str(inp.get("image_base64", ""))
            if not b64:
                return {"error": "Empty image_base64"}
            raw = base64.b64decode(b64.split(",")[-1])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img.thumbnail((1024, 1024))
            res = extract_attrs_batch([img])[0]
            return {"detected_attributes": res["vision_tags"]}
        return {"error": "Text embedding mode disabled on vLLM tag-only worker"}

    items = inp.get("items", []) or []
    headers = inp.get("headers", {}) or {}

    def load_item(it: Dict[str, Any]) -> Optional[Image.Image]:
        b64 = it.get("image_base64")
        if b64:
            try:
                raw = base64.b64decode(str(b64).split(",")[-1])
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                img.thumbnail((1024, 1024))
                return img
            except Exception:
                return None
        return load_image_from_url(str(it.get("url", "")), headers)

    with ThreadPoolExecutor(max_workers=24) as pool:
        loaded = list(pool.map(load_item, items))

    valid_indices = [idx for idx, img in enumerate(loaded) if img is not None]
    valid_imgs = [loaded[idx] for idx in valid_indices if loaded[idx] is not None]
    extracted = extract_attrs_batch(valid_imgs) if valid_imgs else []

    results = []
    ext_pos = 0
    valid_set = set(valid_indices)
    for idx, it in enumerate(items):
        item_id = str(it.get("id", idx))
        if idx in valid_set:
            item_res = extracted[ext_pos]
            ext_pos += 1
            results.append({
                "id": item_id,
                "ok": True,
                "vision_tags": item_res["vision_tags"],
            })
        else:
            results.append({
                "id": item_id,
                "ok": False,
                "error": "Failed to load image",
            })

    return {"results": results}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
