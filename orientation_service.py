"""
Orientation-detection service — a standalone HTTP API (like image_service.py
and scene_service.py, not wired into voice_assistant.py's LLM tool-calling).

    POST /classify-orientation
        multipart form, field "image" -> a JPEG/PNG etc.
        -> {"rotation_degrees": 0 | 90 | 180 | 270, "confidence": 0.94}

`rotation_degrees` is how far COUNTER-CLOCKWISE the input image's content is
rotated relative to upright — not an instruction to rotate it that way. To
correct the image, rotate it CLOCKWISE by that amount:
`image.rotate(-rotation_degrees, expand=True)` in PIL (PIL's rotate() is
CCW-positive, so a negative angle rotates clockwise). This is a single top-1
answer, not a ranked list like /classify's `scenes` array, since this is a
4-way decision, not a top-K label search.

Uses ternaus/check_orientation's pretrained swsl_resnext50_32x4d
(https://github.com/ternaus/check_orientation, Apache-2.0) — trained on
OpenImages for exactly this 4-class rotation task (~91.28% published
validation accuracy) — exported to ONNX and run via ONNX Runtime (CPU
execution provider), same reasoning as image_service.py's YOLO detector and
scene_service.py's Places365 model: this box has no GPU, so avoid needing
torch/timm/check_orientation at runtime — those are only needed by
export_orientation_model.py, run off-box once (see that script's docstring
and ansible/backend.yml for how the resulting orientation.onnx is deployed
via `copy`, not `get_url` — there's no pinned public download for the
exported ONNX form).

Preprocessing replicates check_orientation's own val/test config exactly
(check_orientation/configs/2020-11-16.yaml): a plain 224x224 resize (not
aspect-preserving, no crop — unlike scene_service.py's 256-then-224-crop),
then ImageNet mean/std normalization. Raw logits are exported (not softmax
probabilities), so softmax is applied here in Python, mirroring
scene_service.py's own `softmax()` helper.

Class-order convention (verified against check_orientation's own
dataloaders.py, and cross-checked empirically against PIL's own
ImageOps.exif_transpose() behavior on a synthetic marker image — see
validate_orientation_model.py's docstring): the model's 4 output indices
correspond, in order, to 0/90/180/270 degrees of counter-clockwise rotation
already present in the input relative to upright. No remapping needed.

Runs on the Fedora inference box alongside the other tool/backend services
(see ansible/backend.yml). Requires `models/orientation.onnx`.

Run with:
    uvicorn orientation_service:app --host 0.0.0.0 --port 8096
"""

import io
import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("orientation-service")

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
MODEL_PATH = SERVICE_DIR / "models" / "orientation.onnx"

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_DIMENSION = 6000
MIN_IMAGE_DIMENSION = 10

INPUT_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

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
        raise HTTPException(400, f"could not decode image: {exc}")
    if image.width > MAX_IMAGE_DIMENSION or image.height > MAX_IMAGE_DIMENSION:
        raise HTTPException(
            400, f"image too large ({image.width}x{image.height}), max {MAX_IMAGE_DIMENSION}px per side"
        )
    if image.width < MIN_IMAGE_DIMENSION or image.height < MIN_IMAGE_DIMENSION:
        raise HTTPException(
            400, f"image too small ({image.width}x{image.height}), min {MIN_IMAGE_DIMENSION}px per side"
        )
    # Deliberately no exif_transpose here, unlike image_service.py/
    # scene_service.py — this service exists to judge the orientation of
    # raw, undecoded pixels (photos with missing/ambiguous EXIF, and video
    # frames, which never have EXIF at all); correcting first would defeat
    # the point.
    return image.convert("RGB")


def preprocess(image: Image.Image) -> np.ndarray:
    resized = image.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()


@app.post("/classify-orientation")
async def classify_orientation(image: UploadFile = File(...)):
    data = await read_upload(image)
    pil_image = decode_image(data)

    blob = preprocess(pil_image)
    logits = session.run(None, {input_name: blob})[0][0]
    probs = softmax(logits)

    predicted_index = int(np.argmax(probs))
    rotation_degrees = predicted_index * 90
    confidence = round(float(probs[predicted_index]), 3)

    logger.info(f"classify-orientation: {image.filename!r} ({len(data)} bytes) -> {rotation_degrees}° ({confidence})")
    return {"rotation_degrees": rotation_degrees, "confidence": confidence}
