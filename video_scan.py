"""
video_scan.py — scan /home2/steve for new/changed videos, classify each by
extracting a few representative frames and running them through
image-service (/analyze, port 8092) and scene-service (/classify, port
8093) — the same two services photo_scan.py already uses — and store
aggregated results in the photo-library SQLite database (videos/video_tags
tables) for photo_library_service.py to query via /videos and
/video-categories.

Not a systemd service — run manually (or from cron, if wanted later) as the
`steve` user on the Fedora inference box:

    cd /opt/photo-library
    python3 video_scan.py [options]

Mirrors photo_scan.py's idempotency model exactly: a file already recorded
with a matching (mtime, size) is skipped without any classification cost.
See photo_scan.py's own docstring for the --retry-errors/--force/
--only-unresolved semantics — identical here, just against the
videos/video_tags tables instead of photos/tags.

A video is classified by extracting --frames (default 3) JPEG frames evenly
spaced through the middle 80% of its duration (avoids likely-black
start/end frames), POSTing each to image-service/scene-service exactly like
a photo, then merging all frames' tags into one set per video — max
confidence per (tag_type, label), so "who/what appears anywhere across the
sampled frames" becomes the video's tag set, same shape as a photo's.

Frame extraction uses cv2.VideoCapture, not an ffmpeg subprocess — confirmed
live on the box that this box's system ffmpeg (the `ffmpeg-free` Fedora
package) is built with H.264/HEVC decoding explicitly disabled (patent
licensing; the usual `libopenh264` fallback is present but a non-functional
stub — Fedora's standard "install the real one yourself if you need it"
pattern), so it fails on the large majority of this collection's actual
video codec. The `opencv-python` wheel already on this box (a transitive
dependency of image-service's insightface install, confirmed present) is
built with its own bundled, unrestricted codec support and handles the same
files with no issue — verified directly against real .mp4/.avi/.mov samples
from the collection.

Even with cv2, a real subset of the old ".avi" files (~24% in a random
sample — a specific old camera model whose files have a malformed
zero-sample-rate audio stream) fail to open at all. These are recorded as
ordinary status='error' rows, the same way a truncated JPEG already is for
photo_scan.py — not a bug to chase, just this collection's actual data
quality for that one camera's output.

Options:
    --photos-root PATH   default /home2/steve (same root photo_scan.py
                          uses — videos live in the same tree as photos)
    --db PATH            default ./photo_library.db (next to this script,
                          the same file photo_scan.py/photo_library_service.py
                          already share)
    --workers N          concurrent classification requests (default 4) —
                          benchmark with --limit before raising this; this
                          box's CPU is shared with llama-server/whisper-server
                          (see CLAUDE.md), so more workers isn't guaranteed
                          to be faster.
    --frames N            frames sampled per video (default 3)
    --retry-errors        reprocess previously-errored files too
    --force                reprocess every file regardless of whether it's
                           unchanged — same rationale as photo_scan.py's
                           --force (e.g. after enrolling more people).
    --only-unresolved      like --force, but restricted to exactly the
                           videos that currently have at least one
                           unrecognized face (video_tags.label IS NULL).
    --limit N             stop after processing N new/changed files (useful
                           for benchmarking, or chunking a long run)
    --dry-run              walk + print what would be processed, no HTTP/
                           ffmpeg calls or database writes
"""

import argparse
import io
import logging
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import cv2
import requests
from PIL import Image

# Matches photo_scan.py's umask handling exactly — see its own comment for
# why this matters for the shared SQLite file's -wal/-shm sidecars.
os.umask(0o002)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("video-scan")

DEFAULT_PHOTOS_ROOT = Path("/home2/steve")
DEFAULT_DB_PATH = Path(__file__).parent / "photo_library.db"

IMAGE_SERVICE_URL = "http://localhost:8092/analyze"
SCENE_SERVICE_URL = "http://localhost:8093/classify"
ORIENTATION_SERVICE_URL = "http://localhost:8096/classify-orientation"

# Mirrors photo_scan.py's own constant exactly — see its comment for the
# validation evidence behind this value. Frames extracted via
# cv2.VideoCapture never carry EXIF, so unlike photo_scan.py this threshold
# gates every video, not just an EXIF-less minority.
ORIENTATION_CONFIDENCE_THRESHOLD = 0.9

# Every real-video extension seen in the actual collection — deliberately an
# allowlist, not a denylist, so GoPro .lrv low-res proxy video (of an
# already-counted .mp4) and .thm thumbnail sidecars are skipped without
# special-casing, same philosophy as photo_scan.py's PHOTO_EXTENSIONS.
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".m4v", ".3gp", ".wmv"}

# Mirrors photo_scan.py's own constant exactly.
MIN_SCENE_CONFIDENCE = 0.15

DEFAULT_WORKERS = 4
DEFAULT_FRAMES = 3
PROGRESS_EVERY = 100
REQUEST_TIMEOUT = 30

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS videos (
    id            INTEGER PRIMARY KEY,
    relative_path TEXT NOT NULL UNIQUE,
    filename      TEXT NOT NULL,
    mtime         REAL NOT NULL,
    size          INTEGER NOT NULL,
    duration      REAL,
    status        TEXT NOT NULL CHECK (status IN ('ok', 'error')),
    error_message TEXT,
    scanned_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS video_tags (
    id         INTEGER PRIMARY KEY,
    video_id   INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
    tag_type   TEXT NOT NULL CHECK (tag_type IN ('scene', 'object', 'face')),
    label      TEXT,
    confidence REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_video_tags_video_id ON video_tags(video_id);
CREATE INDEX IF NOT EXISTS idx_video_tags_type_label ON video_tags(tag_type, label COLLATE NOCASE);
"""


def ensure_rotation_column(conn):
    """Mirrors photo_scan.py's ensure_rotation_column exactly — see its
    comment. NULL means no orientation-service correction was applied
    (confidence too low, or the model said the frames were already upright);
    non-NULL records the clockwise correction applied to every sampled frame."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(videos)")}
    if "rotation_degrees" not in existing:
        conn.execute("ALTER TABLE videos ADD COLUMN rotation_degrees INTEGER")


def parse_args():
    parser = argparse.ArgumentParser(description="Scan and classify new videos into the photo-library database.")
    parser.add_argument("--photos-root", type=Path, default=DEFAULT_PHOTOS_ROOT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only-unresolved", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_existing(conn):
    existing = {}
    for relative_path, mtime, size, status in conn.execute("SELECT relative_path, mtime, size, status FROM videos"):
        existing[relative_path] = (mtime, size, status)
    return existing


def load_unresolved_paths(conn):
    """relative_path of every video with at least one currently-unrecognized
    face tag — the targeted candidate set for --only-unresolved. Mirrors
    photo_scan.py's own load_unresolved_paths, against video_tags/videos."""
    rows = conn.execute(
        """
        SELECT DISTINCT v.relative_path
        FROM videos v
        JOIN video_tags t ON t.video_id = v.id
        WHERE t.tag_type = 'face' AND t.label IS NULL
        """
    ).fetchall()
    return {row[0] for row in rows}


def scan_tree(photos_root, existing, retry_errors, force, only_paths=None):
    """Walk photos_root and split real video files into (candidates to
    process, skipped-unchanged count, skipped-errored count). Identical
    shape to photo_scan.py's scan_tree — see its docstring for the
    only_paths/force interaction."""
    candidates = []
    skipped_unchanged = 0
    skipped_errored = 0
    for full_path in photos_root.rglob("*"):
        if not full_path.is_file() or full_path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        relative_path = str(full_path.relative_to(photos_root))
        if only_paths is not None and relative_path not in only_paths:
            continue
        stat = full_path.stat()
        prior = existing.get(relative_path)
        if prior is not None and not force and only_paths is None:
            mtime, size, status = prior
            if status == "ok" and mtime == stat.st_mtime and size == stat.st_size:
                skipped_unchanged += 1
                continue
            if status == "error" and not retry_errors:
                skipped_errored += 1
                continue
        candidates.append((full_path, relative_path, stat))
    return candidates, skipped_unchanged, skipped_errored


def frame_indices(frame_count, frames):
    """Evenly spaced frame indices over the middle 80% of the video —
    avoids likely-black start/end frames. A single frame lands on the
    midpoint."""
    if frames <= 1:
        return [int(frame_count / 2)]
    return [int(frame_count * (0.1 + i * 0.8 / (frames - 1))) for i in range(frames)]


def extract_frames(full_path, frames):
    """Open the video once and pull up to `frames` JPEG-encoded frames,
    evenly spaced through the middle 80% of its duration. Raises if the file
    can't be opened at all (this box's cv2 build handles this collection's
    actual codecs, but a real subset of old .avi files have a malformed
    audio stream that fails to open regardless — see the module docstring)
    or if literally zero frames could be read; a capture that opens fine but
    fails on some individual seek/read still returns whatever succeeded, no
    need to fail the whole video over one bad frame position. Returns
    (list of JPEG bytes, duration in seconds)."""
    cap = cv2.VideoCapture(str(full_path))
    try:
        if not cap.isOpened():
            raise RuntimeError("could not open video (unsupported or corrupt stream)")
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps <= 0 or frame_count <= 0:
            raise RuntimeError(f"invalid fps/frame_count: fps={fps} frame_count={frame_count}")
        duration = frame_count / fps

        jpeg_frames = []
        for idx in frame_indices(frame_count, frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            ok, buf = cv2.imencode(".jpg", frame)
            if ok:
                jpeg_frames.append(buf.tobytes())
        if not jpeg_frames:
            raise RuntimeError("no frames could be read from this video")
        return jpeg_frames, duration
    finally:
        cap.release()


def correct_video_orientation(jpeg_frames, filename_hint):
    """Frames from cv2.VideoCapture never carry EXIF (unlike a photo file),
    so orientation-service is always consulted here — once, on the first
    extracted frame, with the same rotation reused for every other frame in
    the video, since a camera's physical orientation doesn't change
    mid-clip. Returns (possibly-rotated frame bytes, degrees rotated
    clockwise or None if no correction was applied)."""
    resp = requests.post(
        ORIENTATION_SERVICE_URL, files={"image": (filename_hint, jpeg_frames[0])}, timeout=REQUEST_TIMEOUT
    )
    resp.raise_for_status()
    result = resp.json()
    rotation_degrees = result["rotation_degrees"]
    if rotation_degrees == 0 or result["confidence"] < ORIENTATION_CONFIDENCE_THRESHOLD:
        return jpeg_frames, None

    rotated_frames = []
    for frame_bytes in jpeg_frames:
        # rotation_degrees is CCW-relative-to-upright (see
        # orientation_service.py's docstring) — correcting means rotating
        # clockwise by that amount.
        with Image.open(io.BytesIO(frame_bytes)) as image:
            rotated = image.rotate(-rotation_degrees, expand=True)
            buf = io.BytesIO()
            rotated.save(buf, format="JPEG")
            rotated_frames.append(buf.getvalue())
    return rotated_frames, rotation_degrees


def classify_video(full_path, frames):
    """Extract `frames` frames, correct their orientation if needed, and
    classify each via image-service/scene-service. Raises on failure.
    Returns (list of (analyze_result, classify_result) pairs, duration,
    degrees rotated clockwise or None)."""
    jpeg_frames, duration = extract_frames(full_path, frames)
    jpeg_frames, rotation_applied = correct_video_orientation(jpeg_frames, full_path.name)
    results = []
    for i, frame_bytes in enumerate(jpeg_frames):
        frame_name = f"{full_path.stem}_frame{i}.jpg"
        analyze_resp = requests.post(
            IMAGE_SERVICE_URL, files={"image": (frame_name, frame_bytes)}, timeout=REQUEST_TIMEOUT
        )
        analyze_resp.raise_for_status()
        classify_resp = requests.post(
            SCENE_SERVICE_URL, files={"image": (frame_name, frame_bytes)}, timeout=REQUEST_TIMEOUT
        )
        classify_resp.raise_for_status()
        results.append((analyze_resp.json(), classify_resp.json()))
    return results, duration, rotation_applied


def build_video_tags(frame_results):
    """Merge tags across sampled frames: max confidence per (tag_type,
    label) — "who/what appears anywhere across the sampled frames" becomes
    the video's tag set, mirroring photo_scan.py's build_tags shape."""
    best = {}
    for analyze_result, classify_result in frame_results:
        for obj in analyze_result.get("objects", []):
            key = ("object", obj["label"])
            best[key] = max(best.get(key, 0.0), obj["confidence"])
        for face in analyze_result.get("faces", []):
            key = ("face", face["name"])
            best[key] = max(best.get(key, 0.0), face["confidence"])
        for scene in classify_result.get("scenes", []):
            if scene["confidence"] >= MIN_SCENE_CONFIDENCE:
                key = ("scene", scene["label"])
                best[key] = max(best.get(key, 0.0), scene["confidence"])
    return [(tag_type, label, confidence) for (tag_type, label), confidence in best.items()]


def save_result(conn, relative_path, filename, stat, duration, status, error_message, tags, rotation_degrees=None):
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """
        INSERT INTO videos (relative_path, filename, mtime, size, duration, status, error_message, scanned_at, rotation_degrees)
        VALUES (:relative_path, :filename, :mtime, :size, :duration, :status, :error_message, :scanned_at, :rotation_degrees)
        ON CONFLICT(relative_path) DO UPDATE SET
            filename=excluded.filename, mtime=excluded.mtime, size=excluded.size,
            duration=excluded.duration, status=excluded.status,
            error_message=excluded.error_message, scanned_at=excluded.scanned_at,
            rotation_degrees=excluded.rotation_degrees
        """,
        {
            "relative_path": relative_path,
            "filename": filename,
            "mtime": stat.st_mtime,
            "size": stat.st_size,
            "duration": duration,
            "status": status,
            "error_message": error_message,
            "scanned_at": now,
            "rotation_degrees": rotation_degrees,
        },
    )
    video_id = conn.execute("SELECT id FROM videos WHERE relative_path = ?", (relative_path,)).fetchone()[0]
    conn.execute("DELETE FROM video_tags WHERE video_id = ?", (video_id,))
    conn.executemany(
        "INSERT INTO video_tags (video_id, tag_type, label, confidence) VALUES (?, ?, ?, ?)",
        [(video_id, tag_type, label, confidence) for tag_type, label, confidence in tags],
    )
    conn.commit()


def main():
    args = parse_args()

    conn = sqlite3.connect(args.db)
    conn.executescript(SCHEMA_SQL)
    ensure_rotation_column(conn)
    existing = load_existing(conn)
    logger.info(f"loaded {len(existing)} existing video record(s) from {args.db}")

    only_paths = None
    if args.only_unresolved:
        only_paths = load_unresolved_paths(conn)
        logger.info(f"--only-unresolved: restricting to {len(only_paths)} video(s) with a currently-unrecognized face")

    candidates, skipped_unchanged, skipped_errored = scan_tree(
        args.photos_root, existing, args.retry_errors, args.force, only_paths
    )
    if args.limit is not None:
        candidates = candidates[: args.limit]
    logger.info(
        f"{len(candidates)} file(s) to process "
        f"({skipped_unchanged} unchanged skipped, {skipped_errored} errored skipped)"
    )

    if args.dry_run:
        for _, relative_path, _ in candidates:
            print(relative_path)
        conn.close()
        return

    new_count = 0
    error_count = 0
    processed = 0
    start = time.monotonic()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(classify_video, full_path, args.frames): (full_path, relative_path, stat)
            for full_path, relative_path, stat in candidates
        }
        for future in as_completed(futures):
            full_path, relative_path, stat = futures[future]
            try:
                frame_results, duration, rotation_applied = future.result()
                tags = build_video_tags(frame_results)
                save_result(conn, relative_path, full_path.name, stat, duration, "ok", None, tags, rotation_applied)
                new_count += 1
            except Exception as exc:
                logger.warning(f"failed to classify {relative_path}: {exc}")
                try:
                    save_result(conn, relative_path, full_path.name, stat, None, "error", str(exc), [])
                except Exception as save_exc:
                    # A DB write failing here too (e.g. a permissions issue)
                    # must still not abort the run — log loudly and move on.
                    # This file is simply retried next invocation, since it
                    # never got recorded either way.
                    logger.error(f"could not record the error for {relative_path} either: {save_exc}")
                error_count += 1

            processed += 1
            if processed % PROGRESS_EVERY == 0 or processed == len(candidates):
                elapsed = time.monotonic() - start
                rate = processed / elapsed if elapsed > 0 else 0
                eta = (len(candidates) - processed) / rate if rate > 0 else float("inf")
                logger.info(
                    f"progress: {processed}/{len(candidates)} "
                    f"(ok={new_count} errored={error_count}) "
                    f"elapsed={elapsed:.0f}s eta={eta:.0f}s"
                )

    conn.close()
    logger.info(f"done: {new_count} classified, {error_count} errored, {skipped_unchanged} unchanged skipped")


if __name__ == "__main__":
    main()
