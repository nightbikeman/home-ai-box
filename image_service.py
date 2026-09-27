"""
Image classification / face recognition service for the voice assistant's
LLM tool-calling — a standalone HTTP API, not itself wired into
voice_assistant.py (the Pi has no camera input path today).

Endpoints:

    POST /analyze
        multipart form, field "image" -> a JPEG/PNG etc.
        -> {"objects": [{"label", "confidence", "box": [x1,y1,x2,y2]}, ...],
            "faces":   [{"name", "confidence", "box": [x1,y1,x2,y2]}, ...]}
        "name" is null for a detected-but-unrecognized face — not an error.

    POST /enroll
        multipart form: "name" + one or more "images" files, each containing
        exactly one face.
        -> {"name", "embeddings_added", "embeddings_total"}

    GET /enrollments
        -> {"people": [{"name", "embeddings"}, ...]}

    DELETE /enrollments/{name}
        -> {"name", "deleted": true}

Object detection is YOLOv8n via ONNX Runtime (CPU execution provider) —
deliberately not the `ultralytics` package, which pulls in torch; this box
has no GPU and does best with small, quantization-friendly CPU inference
(see CLAUDE.md's whisper.cpp/llama.cpp notes). Face detection+recognition
uses insightface's `FaceAnalysis` (buffalo_s pack) for the same reason
ONNX-Runtime-based inference was chosen for detection, and because
hand-rolling face alignment before embedding is an easy way to silently
degrade recognition quality.

Runs on the Fedora inference box alongside the other tool/backend services
(see ansible/backend.yml). Requires `models/yolov8n.onnx` (see backend.yml
for how it's provisioned — there's no official pinned download URL for it,
it must be exported off-box and copied in) and a warmed insightface model
cache at `models/insightface` (also handled by backend.yml — insightface
has no env-var override for this, only a `root=` constructor kwarg, which
is what both the provisioning step and this file pass).

Run with:
    uvicorn image_service:app --host 0.0.0.0 --port 8092
"""

import io
import logging
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from insightface.app import FaceAnalysis
from PIL import Image, ImageOps, UnidentifiedImageError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("image-service")

app = FastAPI()
# LAN-trust, no-auth model throughout this project (see search/weather
# services) — open CORS so any browser-based client on the LAN (e.g. a
# local test page) can call this cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SERVICE_DIR = Path(__file__).parent
YOLO_MODEL_PATH = SERVICE_DIR / "models" / "yolov8n.onnx"
INSIGHTFACE_MODEL_ROOT = SERVICE_DIR / "models" / "insightface"
KNOWN_FACES_DIR = SERVICE_DIR / "known_faces"

# Bounds worst-case CPU/memory cost per request on this box's weak CPU, same
# motivation as MAX_SNIPPET_CHARS in search_service.py.
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_IMAGE_DIMENSION = 6000
# A degenerate dimension (e.g. a 1px-wide CSS background strip) crashes
# insightface's internal cv2.resize with "Assertion failed: inv_scale_x > 0"
# — confirmed live against a real 1x701 legacy web asset that had ended up
# mixed into the photo collection. Any real photo is far larger than this.
MIN_IMAGE_DIMENSION = 10

YOLO_INPUT_SIZE = 640
CONFIDENCE_THRESHOLD = 0.35
NMS_IOU_THRESHOLD = 0.45

# Cosine similarity against ArcFace embeddings; unvalidated starting point,
# needs empirical tuning against real enrolled photos on this box.
RECOGNITION_THRESHOLD = 0.35

# /enroll's name is unauthenticated user input used as a filename — restrict
# to a safe charset so it can't escape KNOWN_FACES_DIR or collide with dotfiles.
NAME_RE = re.compile(r"^[A-Za-z0-9_\- ]{1,64}$")

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

KNOWN_FACES_DIR.mkdir(parents=True, exist_ok=True)

yolo_session = ort.InferenceSession(str(YOLO_MODEL_PATH), providers=["CPUExecutionProvider"])
yolo_input_name = yolo_session.get_inputs()[0].name

face_app = FaceAnalysis(
    name="buffalo_s",
    root=str(INSIGHTFACE_MODEL_ROOT),
    allowed_modules=["detection", "recognition"],
    providers=["CPUExecutionProvider"],
)
face_app.prepare(ctx_id=-1, det_size=(640, 640))


def normalize(vector):
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def load_known_faces():
    known = {}
    for npz_path in sorted(KNOWN_FACES_DIR.glob("*.npz")):
        known[npz_path.stem] = np.load(npz_path)["embeddings"]
    return known


known_faces = load_known_faces()


def save_known_face(name, embeddings):
    np.savez(KNOWN_FACES_DIR / f"{name}.npz", embeddings=embeddings)


def sanitize_name(name):
    name = name.strip()
    if not NAME_RE.match(name):
        raise HTTPException(400, "name must be 1-64 chars of letters, numbers, spaces, - or _")
    return name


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
        # .load() actually reads pixel data (e.g. "image file is truncated
        # (N bytes not processed)") — confirmed live via photo_scan.py's
        # backfill hitting real truncated files, which crashed this as an
        # unhandled 500 instead of a clean 400 before this except clause.
        raise HTTPException(400, f"could not decode image: {exc}")
    if image.width > MAX_IMAGE_DIMENSION or image.height > MAX_IMAGE_DIMENSION:
        raise HTTPException(
            400, f"image too large ({image.width}x{image.height}), max {MAX_IMAGE_DIMENSION}px per side"
        )
    if image.width < MIN_IMAGE_DIMENSION or image.height < MIN_IMAGE_DIMENSION:
        raise HTTPException(
            400, f"image too small ({image.width}x{image.height}), min {MIN_IMAGE_DIMENSION}px per side"
        )
    # Apply the camera's EXIF Orientation tag before anything downstream
    # reads pixels — otherwise a portrait photo stored sideways-with-a-
    # rotate-me-tag gets detected/enrolled sideways.
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def to_bgr(image: Image.Image) -> np.ndarray:
    # insightface expects cv2.imread-style BGR arrays; Pillow decodes RGB.
    return np.asarray(image)[:, :, ::-1]


def letterbox(image: Image.Image, size=YOLO_INPUT_SIZE):
    w, h = image.size
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = image.resize((new_w, new_h), Image.BILINEAR)
    pad_x, pad_y = (size - new_w) // 2, (size - new_h) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


def compute_iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_box = (box[2] - box[0]) * (box[3] - box[1])
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return intersection / (area_box + area_boxes - intersection + 1e-9)


def non_max_suppression(boxes, scores, iou_threshold):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ious = compute_iou(boxes[i], boxes[rest])
        order = rest[ious <= iou_threshold]
    return keep


def detect_objects(image: Image.Image):
    canvas, scale, pad_x, pad_y = letterbox(image)
    blob = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[np.newaxis, ...]

    # YOLOv8 ONNX output: (1, 84, 8400) = 4 box coords + 80 class scores, per anchor.
    output = yolo_session.run(None, {yolo_input_name: blob})[0][0].T  # -> (8400, 84)

    boxes_xywh = output[:, :4]
    class_scores = output[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(class_scores)), class_ids]

    keep = confidences > CONFIDENCE_THRESHOLD
    boxes_xywh, class_ids, confidences = boxes_xywh[keep], class_ids[keep], confidences[keep]

    # center-x,y,w,h (in the 640x640 letterboxed space) -> x1,y1,x2,y2
    boxes_xyxy = np.column_stack([
        boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2,
        boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2,
        boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2,
        boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2,
    ])

    objects = []
    for i in non_max_suppression(boxes_xyxy, confidences, NMS_IOU_THRESHOLD):
        x1, y1, x2, y2 = boxes_xyxy[i]
        # undo the letterbox: strip padding, then rescale to the original image
        x1, x2 = (float(x1) - pad_x) / scale, (float(x2) - pad_x) / scale
        y1, y2 = (float(y1) - pad_y) / scale, (float(y2) - pad_y) / scale
        objects.append({
            "label": COCO_CLASSES[int(class_ids[i])],
            "confidence": round(float(confidences[i]), 3),
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        })
    return objects


def match_face(embedding):
    best_name, best_score = None, 0.0
    for name, embeddings in known_faces.items():
        score = float(np.max(embeddings @ embedding))
        if score > best_score:
            best_name, best_score = name, score
    if best_name is not None and best_score >= RECOGNITION_THRESHOLD:
        return best_name, round(best_score, 3)
    return None, round(best_score, 3)


def recognize_faces(image: Image.Image):
    faces = face_app.get(to_bgr(image))
    results = []
    for face in faces:
        x1, y1, x2, y2 = face.bbox
        name, confidence = match_face(normalize(face.normed_embedding))
        results.append({
            "name": name,
            "confidence": confidence,
            "box": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
        })
    return results


@app.post("/analyze")
async def analyze(image: UploadFile = File(...)):
    data = await read_upload(image)
    pil_image = decode_image(data)

    objects = detect_objects(pil_image)
    faces = recognize_faces(pil_image)

    logger.info(
        f"analyze: {image.filename!r} ({len(data)} bytes) -> "
        f"objects={[o['label'] for o in objects]} "
        f"faces={[f['name'] or 'unknown' for f in faces]}"
    )
    return {"objects": objects, "faces": faces}


@app.post("/enroll")
async def enroll(name: str = Form(...), images: list[UploadFile] = File(...)):
    name = sanitize_name(name)

    new_embeddings = []
    for upload in images:
        data = await read_upload(upload)
        pil_image = decode_image(data)
        faces = face_app.get(to_bgr(pil_image))
        if len(faces) != 1:
            raise HTTPException(
                400, f"{upload.filename}: expected exactly one face, found {len(faces)}"
            )
        new_embeddings.append(normalize(faces[0].normed_embedding))

    existing = known_faces.get(name)
    combined = (
        np.vstack([existing, new_embeddings]) if existing is not None
        else np.array(new_embeddings, dtype=np.float32)
    )
    known_faces[name] = combined
    save_known_face(name, combined)

    logger.info(f"enrolled {name!r}: +{len(new_embeddings)} embeddings ({len(combined)} total)")
    return {"name": name, "embeddings_added": len(new_embeddings), "embeddings_total": len(combined)}


@app.get("/enrollments")
def list_enrollments():
    return {
        "people": [
            {"name": name, "embeddings": len(embeddings)}
            for name, embeddings in sorted(known_faces.items())
        ]
    }


@app.delete("/enrollments/{name}")
def delete_enrollment(name: str):
    name = sanitize_name(name)
    if name not in known_faces:
        raise HTTPException(404, f"no enrollment for {name!r}")
    del known_faces[name]
    (KNOWN_FACES_DIR / f"{name}.npz").unlink(missing_ok=True)
    logger.info(f"deleted enrollment: {name!r}")
    return {"name": name, "deleted": True}
