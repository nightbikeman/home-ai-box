"""
validate_orientation_model.py — check how well an exported orientation
model (see export_orientation_model.py) generalizes from OpenImages (what
it was trained on) to this actual photo collection, using each JPEG's own
EXIF Orientation tag as ground truth.

Not a systemd service, not part of the deployed pipeline — a one-off,
manually-run sanity check, in the same spirit as photo_scan.py/video_scan.py
but read-only (no database writes, no HTTP calls to other services).

Run with (on-box is fine — only needs onnxruntime + Pillow, both already
present for image_service.py/scene_service.py):

    python3 validate_orientation_model.py [--photos-root PATH] [--model PATH] [--limit N]

Ground-truth mapping (EXIF Orientation tag -> degrees of CCW rotation
present in the raw, undecoded image relative to upright): verified
empirically against PIL's own ImageOps.exif_transpose() behavior, not
assumed from a secondhand description — earlier drafts of this had 6 and 8
backwards. Only unambiguous rotation-only tags are usable ground truth;
values 2/4/5/7 involve a mirror flip this model can't represent, so those
files (and files with no orientation tag, i.e. tag value 1 is the only
"confirmed upright" case, or a genuinely missing tag) are skipped rather
than guessed at.

Inference runs on the raw, undecoded pixel data exactly as photo_scan.py
would hand it to image-service/scene-service today — no pre-transpose —
since that's the real input this model needs to handle in production.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

DEFAULT_PHOTOS_ROOT = Path("/home2/steve/Pictures")
DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "orientation.onnx"

INPUT_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

EXIF_ORIENTATION_TAG = 274

# EXIF tag -> degrees of CCW rotation present in the raw image relative to
# upright (see module docstring — verified against ImageOps.exif_transpose,
# not assumed). 2/4/5/7 (mirrored) are intentionally absent: unmappable to a
# pure rotation.
EXIF_TO_ROTATION_DEGREES = {1: 0, 3: 180, 6: 90, 8: 270}

PHOTO_EXTENSIONS = {".jpg", ".jpeg"}  # EXIF Orientation is a JPEG concern in this collection


def preprocess(image: Image.Image) -> np.ndarray:
    resized = image.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()


def iter_labeled_photos(photos_root: Path):
    """Yield (path, true_rotation_degrees) for every photo under
    photos_root with an unambiguous rotation-only EXIF Orientation tag."""
    for path in photos_root.rglob("*"):
        if path.suffix.lower() not in PHOTO_EXTENSIONS or not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                orientation = image.getexif().get(EXIF_ORIENTATION_TAG)
        except (UnidentifiedImageError, OSError):
            continue
        true_degrees = EXIF_TO_ROTATION_DEGREES.get(orientation)
        if true_degrees is not None:
            yield path, true_degrees


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos-root", type=Path, default=DEFAULT_PHOTOS_ROOT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--limit", type=int, default=None, help="stop after N labeled photos")
    args = parser.parse_args()

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    confusion = Counter()  # (true_degrees, predicted_degrees) -> count
    per_class_total = Counter()
    correct_confidences = []
    incorrect_confidences = []
    total = 0

    for path, true_degrees in iter_labeled_photos(args.photos_root):
        try:
            with Image.open(path) as image:
                blob = preprocess(image)
        except (UnidentifiedImageError, OSError) as exc:
            print(f"skip {path}: {exc}")
            continue

        logits = session.run(None, {input_name: blob})[0][0]
        probs = softmax(logits)
        predicted_index = int(np.argmax(probs))
        predicted_degrees = predicted_index * 90
        confidence = float(probs[predicted_index])

        confusion[(true_degrees, predicted_degrees)] += 1
        per_class_total[true_degrees] += 1
        (correct_confidences if predicted_degrees == true_degrees else incorrect_confidences).append(confidence)

        total += 1
        if args.limit is not None and total >= args.limit:
            break

    if total == 0:
        print("No labeled photos found — check --photos-root and that files carry EXIF Orientation tags.")
        return

    print(f"\nEvaluated {total} photos with an unambiguous rotation-only EXIF tag.\n")

    print("Per-class accuracy:")
    for true_degrees in sorted(per_class_total):
        class_total = per_class_total[true_degrees]
        class_correct = confusion[(true_degrees, true_degrees)]
        print(f"  {true_degrees:>3}°: {class_correct}/{class_total} ({class_correct / class_total:.1%})")

    overall_correct = sum(confusion[(d, d)] for d in per_class_total)
    print(f"\nOverall accuracy: {overall_correct}/{total} ({overall_correct / total:.1%})\n")

    print("Confusion matrix (rows=true, cols=predicted):")
    degrees_order = [0, 90, 180, 270]
    header = "        " + "".join(f"{d:>6}°" for d in degrees_order)
    print(header)
    for true_degrees in degrees_order:
        row = "".join(f"{confusion[(true_degrees, d)]:>7}" for d in degrees_order)
        print(f"  {true_degrees:>4}°{row}")

    if correct_confidences:
        print(f"\nConfidence when correct:   mean={np.mean(correct_confidences):.3f} min={np.min(correct_confidences):.3f}")
    if incorrect_confidences:
        print(f"Confidence when incorrect: mean={np.mean(incorrect_confidences):.3f} max={np.max(incorrect_confidences):.3f}")
        print(
            "\nA confidence threshold for auto-rotation in production should sit above the "
            "'incorrect' distribution's max/mean shown here — see this script's README section "
            "in the plan for how that number feeds photo_scan.py/video_scan.py."
        )


if __name__ == "__main__":
    main()
