"""
Scene classification service — a standalone HTTP API (like image_service.py,
not wired into voice_assistant.py's LLM tool-calling).

    POST /classify
        multipart form, field "image" -> a JPEG/PNG etc.
        -> {"scenes": [{"label": "beach", "confidence": 0.82}, ...]}
        Top TOP_K predictions, most confident first.

Uses a ResNet18 trained on Places365 (365 scene categories — beach,
mountain, forest, bus_station/indoor, etc.), exported to ONNX and run via
ONNX Runtime (CPU execution provider) — same reasoning as image_service.py's
YOLO detector: this box has no GPU, so avoid needing torch at runtime.

The official CSAILVision/places365 repo only distributes a PyTorch
checkpoint (http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar),
not ONNX, so — like image_service.py's YOLO model — it was exported off-box
once (standard torchvision resnet18(num_classes=365), state dict loaded with
'module.' prefixes stripped, torch.onnx.export) and is deployed via `copy`,
not `get_url` (see ansible/backend.yml). The category label file
(categories_places365.txt) *is* directly fetchable from the official GitHub
repo, so that one is a plain `get_url`.

Preprocessing and label parsing deliberately replicate CSAILVision's
reference `run_placesCNN_basic.py` exactly (fixed 256x256 resize, not
aspect-preserving, then 224x224 center crop; ImageNet mean/std
normalization; labels parsed as `line.split(' ')[0][3:]`, stripping the
leading "/x/" category-letter prefix) — any deviation here would silently
skew predictions or misalign labels with indices.

Runs on the Fedora inference box alongside the other tool/backend services
(see ansible/backend.yml). Requires `models/resnet18_places365.onnx` and
`models/categories_places365.txt`.

Run with:
    uvicorn scene_service:app --host 0.0.0.0 --port 8093
"""

import io
import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("scene-service")

app = FastAPI()
# Same LAN-trust, no-auth model as the rest of this project — open CORS so
# a browser-based test page can call this cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SERVICE_DIR = Path(__file__).parent
MODEL_PATH = SERVICE_DIR / "models" / "resnet18_places365.onnx"
CATEGORIES_PATH = SERVICE_DIR / "models" / "categories_places365.txt"

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_DIMENSION = 6000
# Mirrors image_service.py's MIN_IMAGE_DIMENSION for consistency — this
# service's fixed-target-size resize doesn't hit the same insightface
# resize crash, but a degenerate image (e.g. 1px wide) isn't a real photo
# either way, so reject it the same way.
MIN_IMAGE_DIMENSION = 10

TOP_K = 5
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_categories(path):
    categories = [None] * 365
    with open(path) as f:
        for line in f.read().splitlines():
            if not line.strip():
                continue
            name, idx = line.strip().split(" ")
            categories[int(idx)] = name[3:]  # strip leading "/x/" prefix
    return categories


CATEGORIES = load_categories(CATEGORIES_PATH)

session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name


async def read_upload(upload: UploadFile) -> bytes:
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, f"{upload.filename}: exceeds {MAX_UPLOAD_BYTES} byte limit")
    return data


def decode_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except UnidentifiedImageError:
        raise HTTPException(400, "could not decode image — is it a valid JPEG/PNG?")
    except OSError as exc:
        # PIL can open a truncated file's header fine and only fail once
        # .load() actually reads pixel data — see image_service.py's
        # decode_image for the full story (confirmed live via a real
        # truncated file in photo_scan.py's backfill).
        raise HTTPException(400, f"could not decode image: {exc}")
    if image.width > MAX_IMAGE_DIMENSION or image.height > MAX_IMAGE_DIMENSION:
        raise HTTPException(
            400, f"image too large ({image.width}x{image.height}), max {MAX_IMAGE_DIMENSION}px per side"
        )
    if image.width < MIN_IMAGE_DIMENSION or image.height < MIN_IMAGE_DIMENSION:
        raise HTTPException(
            400, f"image too small ({image.width}x{image.height}), min {MIN_IMAGE_DIMENSION}px per side"
        )
    # Apply the camera's EXIF Orientation tag before classification — a
    # photo stored sideways-with-a-rotate-me-tag would otherwise get scene-
    # classified sideways.
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def preprocess(image: Image.Image) -> np.ndarray:
    resized = image.resize((256, 256), Image.BILINEAR)
    left = top = (256 - 224) // 2
    cropped = resized.crop((left, top, left + 224, top + 224))
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()


@app.post("/classify")
async def classify(image: UploadFile = File(...)):
    data = await read_upload(image)
    pil_image = decode_image(data)

    blob = preprocess(pil_image)
    logits = session.run(None, {input_name: blob})[0][0]
    probs = softmax(logits)

    top_indices = np.argsort(probs)[::-1][:TOP_K]
    scenes = [{"label": CATEGORIES[i], "confidence": round(float(probs[i]), 3)} for i in top_indices]

    logger.info(f"classify: {image.filename!r} ({len(data)} bytes) -> {scenes[0]['label']} ({scenes[0]['confidence']})")
    return {"scenes": scenes}
