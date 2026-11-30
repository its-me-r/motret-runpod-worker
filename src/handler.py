"""
RunPod Serverless Handler untuk MOTRET.IN
- YOLOv8n deteksi & pemisahan subjek depan (motor, helm_depan, jaket_depan)
- Klasifikasi warna CIELAB pada crop interior masing-masing zona
- Vektor multimodal 1024-dimensi (jinaai/jina-clip-v2) mendukung Bahasa Indonesia & gambar
"""

import base64
import io
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
import runpod
import torch
from PIL import Image
from transformers import AutoModel
from ultralytics import YOLO

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMBED_DIM = 1024

print(f"[INIT] Loading YOLOv8n & jinaai/jina-clip-v2 on {DEVICE}...", flush=True)
try:
    yolo_model = YOLO("yolov8n.pt")
    clip_dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    clip_model = AutoModel.from_pretrained(
        "jinaai/jina-clip-v2",
        trust_remote_code=True,
        torch_dtype=clip_dtype,
    ).to(DEVICE)
    clip_model.eval()
except Exception:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)

# Daftar label tipe motor populer Indonesia (display_label, prompt_text)
MOTOR_PROTOTYPES: List[Tuple[str, str]] = [
    ("Honda BeAT", "motor matic kecil Honda BeAT scooter Indonesia"),
    ("Honda Vario 125 / 150 / 160", "motor matic Honda Vario 125 150 160 sporty scooter"),
    ("Honda Scoopy / Stylo", "motor matic retro bulat Honda Scoopy Stylo 160 scooter"),
    ("Honda PCX 150 / 160", "motor maxi matic bongsor Honda PCX 160 scooter"),
    ("Honda ADV 150 / 160", "motor matic adventure Honda ADV 150 160 windshield"),
    ("Honda CBR150R / CBR250RR", "motor sport fairing Honda CBR150R CBR250RR sportbike"),
    ("Honda CB150R / Streetfire", "motor sport naked Honda CB150R Streetfire"),
    ("Honda CRF150L / Trail", "motor trail supermoto Honda CRF150L dirtbike"),
    ("Yamaha Mio / Gear / Fino", "motor matic kecil Yamaha Mio Fino scooter"),
    ("Yamaha Aerox 155", "motor matic sporty Yamaha Aerox 155 Maxi"),
    ("Yamaha NMAX 155 / XMAX 250", "motor maxi matic bongsor Yamaha NMAX XMAX scooter"),
    ("Yamaha Fazzio / Grand Filano", "motor matic retro Yamaha Fazzio Grand Filano"),
    ("Yamaha R15 / R25", "motor sport fairing Yamaha YZF R15 R25 sportbike"),
    ("Yamaha MT-15 / MT-25 / XSR155", "motor sport naked neo retro Yamaha MT XSR"),
    ("Yamaha WR155", "motor trail supermoto Yamaha WR155R"),
    ("Kawasaki Ninja 250 / ZX-25R", "motor sport fairing hijau hitam Kawasaki Ninja 250 ZX25R sportbike"),
    ("Kawasaki KLX 150 / D-Tracker", "motor trail supermoto Kawasaki KLX D-Tracker"),
    ("Kawasaki W175", "motor retro klasik Kawasaki W175 classic"),
    ("Suzuki GSX-R150 / Satria FU", "motor sport ramping Suzuki GSX R150 Satria FU"),
    ("Vespa Sprint / Primavera / LX", "skuter matic klasik besi Vespa Sprint Primavera scooter"),
    ("Ducati Panigale / Monster", "moge sport fairing merah Ducati Panigale Monster superbike"),
    ("BMW GS / S1000RR", "moge sport adventure BMW S1000RR R1250GS big bike"),
    ("Harley-Davidson Cruiser", "moge cruiser chopper Harley-Davidson V-Twin"),
    ("Motor Custom Cafe Racer / Scrambler / Japstyle", "motor custom cafe racer scrambler japstyle bobber chopper"),
]

# Referensi warna CIELAB selaras dengan template visual-attributes.js
COLOR_PALETTE_RGB: Dict[str, Tuple[int, int, int]] = {
    "Hitam": (22, 22, 25),
    "Putih": (238, 238, 240),
    "Abu-abu / Silver": (145, 148, 154),
    "Merah": (205, 35, 40),
    "Biru": (35, 95, 210),
    "Hijau": (40, 160, 70),
    "Kuning": (235, 200, 35),
    "Orange": (235, 115, 30),
    "Cokelat": (125, 80, 50),
    "Ungu": (135, 55, 175),
    "Cyan / Tosca": (35, 180, 185),
    "Pink / Magenta": (225, 75, 155),
}

_palette_names = list(COLOR_PALETTE_RGB.keys())
_palette_rgb = np.array([COLOR_PALETTE_RGB[k] for k in _palette_names], dtype=np.uint8).reshape(1, -1, 3)
_palette_lab = cv2.cvtColor(_palette_rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)


def to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().float().numpy()
    return np.asarray(arr, dtype=np.float32)


def l2_normalize(vec: np.ndarray) -> List[float]:
    arr = to_numpy(vec).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.astype(np.float32).tolist()


try:
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
            _proto_raw = to_numpy(
                clip_model.encode_text([p[1] for p in MOTOR_PROTOTYPES], truncate_dim=EMBED_DIM)
            )
        _proto_norms = np.linalg.norm(_proto_raw, axis=1, keepdims=True)
        _proto_norms[_proto_norms == 0] = 1.0
        _proto_emb = _proto_raw / _proto_norms
    print("[INIT] Prototypes encoded. Starting RunPod Serverless worker...", flush=True)
except Exception:
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    sys.exit(1)


def classify_crop_color(rgb_img: np.ndarray, box: Tuple[int, int, int, int]) -> str:
    h, w = rgb_img.shape[:2]
    x1, y1, x2, y2 = [max(0, int(v)) for v in box]
    x2, y2 = min(w, x2), min(h, y2)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return ""
    crop = rgb_img[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    # Fokus bagian tengah kotak untuk membuang background aspal / pepohonan di tepi
    mx1, mx2 = int(cw * 0.22), int(cw * 0.78)
    my1, my2 = int(ch * 0.22), int(ch * 0.78)
    core = crop[max(0, my1):max(my1 + 2, my2), max(0, mx1):max(mx1 + 2, mx2)]
    small = cv2.resize(core, (24, 24), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)

    med_lab = np.median(lab, axis=0)
    dists = np.linalg.norm(_palette_lab - med_lab, axis=1)
    return _palette_names[int(np.argmin(dists))]


def detect_sunmori_regions(rgb_img: np.ndarray) -> Dict[str, Any]:
    res = yolo_model.predict(rgb_img, classes=[0, 3], conf=0.30, verbose=False)[0]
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

    h, w = rgb_img.shape[:2]
    attrs: Dict[str, str] = {
        "tipe_motor": "",
        "warna_motor": "",
        "warna_helm_depan": "",
        "warna_jaket_depan": "",
    }
    motor_crop: Optional[Image.Image] = None

    if motors:
        # Motor paling dominan & paling depan (y2 terbesar di frame)
        main_motor = max(motors, key=lambda m: (m["area"] * 0.7) + (m["y2"] * w * 0.3))
        mx1, my1, mx2, my2 = main_motor["box"]
        body_box = (
            int(mx1 + (mx2 - mx1) * 0.18),
            int(my1 + (my2 - my1) * 0.25),
            int(mx2 - (mx2 - mx1) * 0.18),
            int(my1 + (my2 - my1) * 0.75),
        )
        attrs["warna_motor"] = classify_crop_color(rgb_img, body_box)

        cx1, cy1 = max(0, int(mx1)), max(0, int(my1))
        cx2, cy2 = min(w, int(mx2)), min(h, int(my2))
        if cx2 - cx1 >= 16 and cy2 - cy1 >= 16:
            motor_crop = Image.fromarray(rgb_img[cy1:cy2, cx1:cx2])

        if persons:
            def overlap_score(p: Dict[str, Any]) -> float:
                px1, py1, px2, py2 = p["box"]
                ix1, iy1 = max(mx1, px1), max(my1, py1)
                ix2, iy2 = min(mx2, px2), min(my2, py2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                return inter + (p["area"] * 0.25)

            front_rider = max(persons, key=overlap_score)
            px1, py1, px2, py2 = front_rider["box"]
            pw = px2 - px1
            ph = py2 - py1

            helmet_box = (
                int(px1 + pw * 0.22),
                int(py1),
                int(px2 - pw * 0.22),
                int(py1 + ph * 0.24),
            )
            jacket_box = (
                int(px1 + pw * 0.20),
                int(py1 + ph * 0.25),
                int(px2 - pw * 0.20),
                int(py1 + ph * 0.56),
            )
            attrs["warna_helm_depan"] = classify_crop_color(rgb_img, helmet_box)
            attrs["warna_jaket_depan"] = classify_crop_color(rgb_img, jacket_box)

    return {"attrs": attrs, "motor_crop": motor_crop}


def encode_images_and_attrs(pil_images: List[Image.Image]) -> List[Dict[str, Any]]:
    if not pil_images:
        return []

    rgb_list = [np.array(img.convert("RGB")) for img in pil_images]
    det_results = [detect_sunmori_regions(rgb) for rgb in rgb_list]

    motor_crops = [
        d["motor_crop"] if d["motor_crop"] is not None else pil_images[i]
        for i, d in enumerate(det_results)
    ]

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
            full_embs = to_numpy(clip_model.encode_image(pil_images, truncate_dim=EMBED_DIM))
            crop_embs = to_numpy(clip_model.encode_image(motor_crops, truncate_dim=EMBED_DIM))

    outputs: List[Dict[str, Any]] = []
    for i, d in enumerate(det_results):
        attrs = d["attrs"]
        c_vec = crop_embs[i]
        c_norm = float(np.linalg.norm(c_vec))
        if c_norm > 0.0:
            sims = _proto_emb @ (c_vec / c_norm)
            best_idx = int(np.argmax(sims))
            if float(sims[best_idx]) >= 0.16:
                attrs["tipe_motor"] = MOTOR_PROTOTYPES[best_idx][0]

        outputs.append({
            "embedding": l2_normalize(full_embs[i]),
            "vision_tags": attrs,
        })
    return outputs


def load_image_from_url(url: str, headers: Dict[str, str]) -> Optional[Image.Image]:
    if not url:
        return None
    try:
        r = requests.get(url, headers=headers, timeout=20)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        img.thumbnail((960, 960))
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
            img.thumbnail((960, 960))
            res = encode_images_and_attrs([img])[0]
            return {
                "embedding": res["embedding"],
                "detected_attributes": res["vision_tags"],
            }

        text = str(inp.get("text", "")).strip()
        if not text:
            return {"error": "Empty text query"}
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                t_emb = to_numpy(clip_model.encode_text([text], truncate_dim=EMBED_DIM))[0]
        return {"embedding": l2_normalize(t_emb)}

    # Default: index_batch (menerima items: [{id, url}...] atau {id, image_base64})
    items = inp.get("items", []) or []
    headers = inp.get("headers", {}) or {}

    def load_item(it: Dict[str, Any]) -> Optional[Image.Image]:
        b64 = it.get("image_base64")
        if b64:
            try:
                raw = base64.b64decode(str(b64).split(",")[-1])
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                img.thumbnail((960, 960))
                return img
            except Exception:
                return None
        return load_image_from_url(str(it.get("url", "")), headers)

    with ThreadPoolExecutor(max_workers=12) as pool:
        loaded = list(pool.map(load_item, items))

    valid_indices = [idx for idx, img in enumerate(loaded) if img is not None]
    valid_imgs = [loaded[idx] for idx in valid_indices if loaded[idx] is not None]
    encoded = encode_images_and_attrs(valid_imgs) if valid_imgs else []

    results: List[Dict[str, Any]] = [
        {"id": it.get("id"), "ok": False, "error": "Failed to load image"} for it in items
    ]
    for pos, orig_idx in enumerate(valid_indices):
        results[orig_idx] = {
            "id": items[orig_idx].get("id"),
            "ok": True,
            "embedding": encoded[pos]["embedding"],
            "vision_tags": encoded[pos]["vision_tags"],
        }

    return {"results": results}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
