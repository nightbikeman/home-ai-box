"""
photo_scan.py — scan /home2/steve/Pictures for new/changed photos, classify
each via image-service (/analyze, port 8092) and scene-service (/classify,
port 8093) — both already running on this box — and store results in the
photo-library SQLite database for photo_library_service.py to query.

Not a systemd service — run manually (or from cron, if wanted later) as the
`steve` user on the Fedora inference box:

    cd /opt/photo-library
    python3 photo_scan.py [options]

Idempotent and safe to re-run any time new photos arrive: a file already
recorded with a matching (mtime, size) is skipped without any classification
cost, so repeat invocations only pay for genuinely new or changed files. A
file that previously errored (corrupt/unreadable/etc) stays skipped on
future runs unless --retry-errors is passed, so one bad file doesn't cost
classification time on every future scan. Pass --force to override the
unchanged-file skip entirely and reclassify everything — e.g. after
enrolling more people in image-service, since recognition improving doesn't
change any file's mtime/size on its own.

Options:
    --photos-root PATH   default /home2/steve/Pictures
    --db PATH            default ./photo_library.db (next to this script)
    --workers N          concurrent classification requests (default 4) —
                          benchmark with --limit before raising this; this
                          box's CPU is shared with llama-server/whisper-server
                          (see CLAUDE.md), so more workers isn't guaranteed
                          to be faster.
    --retry-errors        reprocess previously-errored files too
    --force                reprocess every file regardless of whether it's
                           unchanged — needed to pick up better recognition
                           after enrolling more people in image-service,
                           since a matching (mtime, size) would otherwise
                           skip it even though a fresh /analyze could now
                           return a different, more accurate face label.
                           Pays full classification cost for the whole
                           library — benchmark with --limit first.
    --only-unresolved      like --force, but restricted to exactly the
                           photos that currently have at least one
                           unrecognized face (tags.label IS NULL) — an
                           already-correctly-labeled photo can't improve
                           from a rescan, so this targets just the ones that
                           can, at a fraction of --force's full-library
                           cost. Implies forcing those specific files
                           regardless of --force.
    --limit N             stop after processing N new/changed files (useful
                           for benchmarking, or chunking a long run)
    --dry-run              walk + print what would be processed, no HTTP
                           calls or database writes
    --places-only          skip classification entirely and only (re)do the
                           place lookup for already-classified ('ok') photos
                           whose places_checked_at is NULL — i.e. never
                           checked, or place-service was unreachable last
                           time. No ML calls, just an EXIF read and one cheap
                           place-service request per photo with GPS, so this
                           is how the existing library gets backfilled. With
                           --force, redoes every 'ok' photo (e.g. after
                           place-service picked up a new dataset release).

Place tagging: a photo with EXIF GPS is looked up in place-service (/place,
port 8100) — the nearest named hill within its default radius, and any
national park / national landscape / national scenic area it was taken in —
and the results stored in the places table (a separate table rather than new
tags rows, since tags.tag_type's CHECK constraint can't be widened in place
in SQLite). A place-service failure never fails the photo itself: it's
logged, places_checked_at is left NULL, and the next --places-only run
retries it. A photo with no GPS is recorded as checked with no places.
"""

import argparse
import io
import logging
import math
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image, UnidentifiedImageError

# steve's default umask (0022) strips the group-write bit from any file this
# script creates, including SQLite's -wal/-shm sidecar files — but the
# photo-library-service systemd user also needs group access to the same
# files (shared via the photo-library group, see ansible/backend.yml).
# Confirmed live: without this, the query service or this scanner can end up
# locking the other out with "attempt to write a readonly database" the
# moment either side creates/recreates a sidecar file under a stricter
# umask. The systemd unit sets the matching UMask=0002 for its side.
os.umask(0o002)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("photo-scan")

DEFAULT_PHOTOS_ROOT = Path("/home2/steve")
DEFAULT_DB_PATH = Path(__file__).parent / "photo_library.db"

IMAGE_SERVICE_URL = "http://localhost:8092/analyze"
SCENE_SERVICE_URL = "http://localhost:8093/classify"
ORIENTATION_SERVICE_URL = "http://localhost:8096/classify-orientation"
PLACE_SERVICE_URL = "http://localhost:8100/place"

EXIF_ORIENTATION_TAG = 274
EXIF_GPS_IFD = 0x8825
GPS_LATITUDE_REF, GPS_LATITUDE, GPS_LONGITUDE_REF, GPS_LONGITUDE = 1, 2, 3, 4

# A clean, unambiguous rotation-only EXIF tag needs no ML call at all —
# image_service.py/scene_service.py apply ImageOps.exif_transpose()
# themselves. Only a missing tag or a mirrored one (2/4/5/7, which no pure
# rotation can fix) falls back to orientation-service.
EXIF_ORIENTATIONS_NEEDING_NO_CORRECTION = {1, 3, 6, 8}

# Below this, a low-confidence orientation-service guess is more likely to
# introduce a wrong rotation than to fix a real one. Validated against a
# real 300-photo sample from this collection (validate_orientation_model.py,
# 2026-09-16): the one genuine misprediction in that sample (an extreme
# macro shot with no orientation cues) scored 0.806, safely below this
# threshold, while every confirmed-correct prediction scored 0.865+ — 0.9
# sits cleanly between the two. (A separate batch of 16 "mismatches" in that
# same run turned out to be a specific GoPro model always writing EXIF
# Orientation=1 regardless of true orientation — not model error, but
# irrelevant to this constant either way, since a clean EXIF tag skips the
# ML call entirely before confidence is ever checked; see
# correct_orientation()'s docstring.)
ORIENTATION_CONFIDENCE_THRESHOLD = 0.9

# Every real-photo extension seen in the actual collection — deliberately an
# allowlist, not a denylist, so GoPro .thm thumbnail sidecars, .lrv proxy
# video, and actual video/audio files are skipped without special-casing.
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".gif"}

# GNOME's default screenshot filename convention ("Screenshot from ...",
# "Screenshot at ..."), confirmed present in the real collection — these are
# real image files (usually .png) but not photos, and classifying them
# produces nonsense (models trained on real-world photos, run against UI
# screenshots): confirmed live, one batch tagged desktop screenshots as
# "boat"/"server_room"/"canal/urban".
SCREENSHOT_PREFIX = "screenshot"

# Places365 top-5 predictions below this are noise, not a real category
# match — unvalidated starting point (like RECOGNITION_THRESHOLD in
# image_service.py), sanity-check against real photos before a full backfill.
MIN_SCENE_CONFIDENCE = 0.15

DEFAULT_WORKERS = 4
PROGRESS_EVERY = 100
REQUEST_TIMEOUT = 30

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS photos (
    id            INTEGER PRIMARY KEY,
    relative_path TEXT NOT NULL UNIQUE,
    filename      TEXT NOT NULL,
    mtime         REAL NOT NULL,
    size          INTEGER NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('ok', 'error')),
    error_message TEXT,
    scanned_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tags (
    id         INTEGER PRIMARY KEY,
    photo_id   INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    tag_type   TEXT NOT NULL CHECK (tag_type IN ('scene', 'object', 'face')),
    label      TEXT,
    confidence REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tags_photo_id ON tags(photo_id);
CREATE INDEX IF NOT EXISTS idx_tags_type_label ON tags(tag_type, label COLLATE NOCASE);

CREATE TABLE IF NOT EXISTS places (
    id          INTEGER PRIMARY KEY,
    photo_id    INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    place_type  TEXT NOT NULL CHECK (place_type IN ('area', 'hill')),
    label       TEXT NOT NULL,
    designation TEXT,
    distance_m  REAL
);

CREATE INDEX IF NOT EXISTS idx_places_photo_id ON places(photo_id);
CREATE INDEX IF NOT EXISTS idx_places_type_label ON places(place_type, label COLLATE NOCASE);
"""


def ensure_face_box_columns(conn):
    """tags already has ~140k+ rows in production, so unlike everything
    else in SCHEMA_SQL this can't be a plain CREATE TABLE IF NOT EXISTS —
    needs an idempotent ALTER TABLE instead. Nullable, only ever populated
    for tag_type='face' rows (see build_tags); duplicated in
    photo_library_service.py per this repo's per-service duplication
    convention, same as SCHEMA_SQL itself."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(tags)")}
    for col in ("box_x1", "box_y1", "box_x2", "box_y2"):
        if col not in existing:
            conn.execute(f"ALTER TABLE tags ADD COLUMN {col} REAL")


def ensure_rotation_column(conn):
    """NULL means the photo needed no orientation-service correction
    (a clean EXIF tag, or none applied because confidence was too low) —
    non-NULL records the clockwise correction actually applied before
    classification, for auditability."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(photos)")}
    if "rotation_degrees" not in existing:
        conn.execute("ALTER TABLE photos ADD COLUMN rotation_degrees INTEGER")


def ensure_place_columns(conn):
    """EXIF GPS position (NULL if the photo has none) and when place-service
    was last successfully consulted for it — NULL means never, or it was
    unreachable, and is what --places-only picks up."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(photos)")}
    for col, col_type in (("latitude", "REAL"), ("longitude", "REAL"), ("places_checked_at", "TEXT")):
        if col not in existing:
            conn.execute(f"ALTER TABLE photos ADD COLUMN {col} {col_type}")


def parse_args():
    parser = argparse.ArgumentParser(description="Scan and classify new photos into the photo-library database.")
    parser.add_argument("--photos-root", type=Path, default=DEFAULT_PHOTOS_ROOT)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only-unresolved", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--places-only", action="store_true")
    return parser.parse_args()


def load_existing(conn):
    existing = {}
    for relative_path, mtime, size, status in conn.execute("SELECT relative_path, mtime, size, status FROM photos"):
        existing[relative_path] = (mtime, size, status)
    return existing


def load_unresolved_paths(conn):
    """relative_path of every photo with at least one currently-unrecognized
    face tag — the targeted candidate set for --only-unresolved. Mirrors
    photo_library_service.py's "unknown_face" category query."""
    rows = conn.execute(
        """
        SELECT DISTINCT p.relative_path
        FROM photos p
        JOIN tags t ON t.photo_id = p.id
        WHERE t.tag_type = 'face' AND t.label IS NULL
        """
    ).fetchall()
    return {row[0] for row in rows}


def scan_tree(photos_root, existing, retry_errors, force, only_paths=None):
    """Walk photos_root and split real-photo files into (candidates to
    process, skipped-unchanged count, skipped-errored count).

    only_paths, if given, restricts candidates to exactly that set of
    relative_path values and always reprocesses them regardless of whether
    they're unchanged — the whole point of --only-unresolved is to
    reclassify files whose mtime/size never changed but recognition might
    now differ, so the usual unchanged-file skip doesn't apply to them."""
    candidates = []
    skipped_unchanged = 0
    skipped_errored = 0
    for full_path in photos_root.rglob("*"):
        if not full_path.is_file() or full_path.suffix.lower() not in PHOTO_EXTENSIONS:
            continue
        if full_path.name.lower().startswith(SCREENSHOT_PREFIX):
            continue
        relative_path = str(full_path.relative_to(photos_root))
        if only_paths is not None and relative_path not in only_paths:
            continue
        stat = full_path.stat()
        prior = existing.get(relative_path)
        # --force (and --only-unresolved, for whatever survived the filter
        # above) bypasses this whole prior-record check, so even an
        # unchanged 'ok' file gets reclassified — the only way to pick up a
        # newly-enrolled person's face on a photo whose mtime/size never
        # changed.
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


def correct_orientation(data, filename):
    """Rotate a photo's bytes upright before classification if needed.
    Returns (possibly-rotated bytes, degrees rotated clockwise or None if no
    correction was applied). A clean EXIF tag is left entirely alone — it's
    corrected downstream by image-service/scene-service's own
    exif_transpose — so this only ever calls orientation-service for a
    missing or mirrored tag, the one case those services can't self-correct."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            orientation = image.getexif().get(EXIF_ORIENTATION_TAG)
    except (UnidentifiedImageError, OSError):
        return data, None
    if orientation in EXIF_ORIENTATIONS_NEEDING_NO_CORRECTION:
        return data, None

    resp = requests.post(ORIENTATION_SERVICE_URL, files={"image": (filename, data)}, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    result = resp.json()
    rotation_degrees = result["rotation_degrees"]
    if rotation_degrees == 0 or result["confidence"] < ORIENTATION_CONFIDENCE_THRESHOLD:
        return data, None

    with Image.open(io.BytesIO(data)) as image:
        # rotation_degrees is CCW-relative-to-upright (see orientation_service.py's
        # docstring) — correcting means rotating clockwise by that amount.
        rotated = image.rotate(-rotation_degrees, expand=True)
        buf = io.BytesIO()
        rotated.save(buf, format=image.format or "JPEG")
        return buf.getvalue(), rotation_degrees


def read_gps(data):
    """(latitude, longitude) in decimal degrees from EXIF GPS, or None if
    the photo has none or it's unusable. 0,0 is rejected — it's what some
    cameras write before getting a fix, not a real position."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            gps = image.getexif().get_ifd(EXIF_GPS_IFD)
    except (UnidentifiedImageError, OSError):
        return None

    def to_degrees(dms, ref):
        degrees, minutes, seconds = (float(v) for v in dms)
        value = degrees + minutes / 60 + seconds / 3600
        if isinstance(ref, bytes):
            ref = ref.decode(errors="ignore")
        return -value if str(ref).strip().upper() in ("S", "W") else value

    try:
        lat = to_degrees(gps[GPS_LATITUDE], gps.get(GPS_LATITUDE_REF, "N"))
        lon = to_degrees(gps[GPS_LONGITUDE], gps.get(GPS_LONGITUDE_REF, "E"))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)) or abs(lat) > 90 or abs(lon) > 180:
        return None
    if lat == 0 and lon == 0:
        return None
    return lat, lon


def lookup_places(data):
    """Returns (gps, places, checked): gps is (lat, lon) or None, places a
    list of (place_type, label, designation, distance_m) tuples, and checked
    False only when place-service itself failed — which is logged here and
    deliberately never raised, so it can't fail a photo's classification."""
    gps = read_gps(data)
    if gps is None:
        return None, [], True
    try:
        resp = requests.get(PLACE_SERVICE_URL, params={"lat": gps[0], "lon": gps[1]}, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        result = resp.json()
    except Exception as exc:
        logger.warning(f"place-service lookup failed for {gps}: {exc}")
        return gps, [], False
    places = [("area", area["name"], area["designation"], None) for area in result["areas"]]
    if result["hill"]["near"]:
        places.append(("hill", result["hill"]["name"], None, result["hill"]["distance_m"]))
    return gps, places, True


def classify_photo(full_path):
    """Call image-service and scene-service for one photo, plus
    place-service if it has GPS. Raises on classification failure only."""
    with open(full_path, "rb") as f:
        data = f.read()
    # Before orientation correction — a rotated re-save drops the EXIF.
    place_result = lookup_places(data)
    data, rotation_applied = correct_orientation(data, full_path.name)
    analyze_resp = requests.post(
        IMAGE_SERVICE_URL, files={"image": (full_path.name, data)}, timeout=REQUEST_TIMEOUT
    )
    analyze_resp.raise_for_status()
    classify_resp = requests.post(
        SCENE_SERVICE_URL, files={"image": (full_path.name, data)}, timeout=REQUEST_TIMEOUT
    )
    classify_resp.raise_for_status()
    return analyze_resp.json(), classify_resp.json(), rotation_applied, place_result


def places_for_path(full_path):
    with open(full_path, "rb") as f:
        return lookup_places(f.read())


def build_tags(analyze_result, classify_result):
    """Returns (tag_type, label, confidence, box) tuples — box is
    image_service.py's own [x1,y1,x2,y2] for a face, None for anything
    else (scene/object tags have no position)."""
    tags = []
    for obj in analyze_result.get("objects", []):
        tags.append(("object", obj["label"], obj["confidence"], None))
    for face in analyze_result.get("faces", []):
        tags.append(("face", face["name"], face["confidence"], face["box"]))
    for scene in classify_result.get("scenes", []):
        if scene["confidence"] >= MIN_SCENE_CONFIDENCE:
            tags.append(("scene", scene["label"], scene["confidence"], None))
    return tags


def save_places(conn, photo_id, place_result):
    """place_result=None clears everything (an errored photo). A failed
    lookup keeps whatever places were recorded before — an outage mid
    --places-only --force shouldn't wipe existing tags — and just marks the
    photo for retry."""
    gps, places, checked = place_result or (None, [], True)
    conn.execute(
        "UPDATE photos SET latitude = ?, longitude = ?, places_checked_at = ? WHERE id = ?",
        (*(gps if gps else (None, None)), datetime.now(timezone.utc).isoformat() if checked else None, photo_id),
    )
    if not checked:
        return
    conn.execute("DELETE FROM places WHERE photo_id = ?", (photo_id,))
    conn.executemany(
        "INSERT INTO places (photo_id, place_type, label, designation, distance_m) VALUES (?, ?, ?, ?, ?)",
        [(photo_id, *place) for place in places],
    )


def save_result(conn, relative_path, filename, stat, status, error_message, tags, rotation_degrees=None, place_result=None):
    now = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """
        INSERT INTO photos (relative_path, filename, mtime, size, status, error_message, scanned_at, rotation_degrees)
        VALUES (:relative_path, :filename, :mtime, :size, :status, :error_message, :scanned_at, :rotation_degrees)
        ON CONFLICT(relative_path) DO UPDATE SET
            filename=excluded.filename, mtime=excluded.mtime, size=excluded.size,
            status=excluded.status, error_message=excluded.error_message, scanned_at=excluded.scanned_at,
            rotation_degrees=excluded.rotation_degrees
        """,
        {
            "relative_path": relative_path,
            "filename": filename,
            "mtime": stat.st_mtime,
            "size": stat.st_size,
            "status": status,
            "error_message": error_message,
            "scanned_at": now,
            "rotation_degrees": rotation_degrees,
        },
    )
    photo_id = conn.execute("SELECT id FROM photos WHERE relative_path = ?", (relative_path,)).fetchone()[0]
    conn.execute("DELETE FROM tags WHERE photo_id = ?", (photo_id,))
    conn.executemany(
        """
        INSERT INTO tags (photo_id, tag_type, label, confidence, box_x1, box_y1, box_x2, box_y2)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (photo_id, tag_type, label, confidence, *(box if box else (None, None, None, None)))
            for tag_type, label, confidence, box in tags
        ],
    )
    # An errored photo has no place lookup either (place_result=None); its
    # stale places from a previous ok scan of an older version of the file
    # are cleared too.
    save_places(conn, photo_id, place_result)
    conn.commit()


def run_places_only(conn, args):
    """--places-only: place lookup for already-'ok' photos, no classification."""
    where = "status = 'ok'" if args.force else "status = 'ok' AND places_checked_at IS NULL"
    rows = conn.execute(f"SELECT id, relative_path FROM photos WHERE {where} ORDER BY relative_path").fetchall()
    if args.limit is not None:
        rows = rows[: args.limit]
    logger.info(f"--places-only: {len(rows)} photo(s) to look up")
    if args.dry_run:
        for _, relative_path in rows:
            print(relative_path)
        return

    with_places = failed = missing = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(places_for_path, args.photos_root / relative_path): (photo_id, relative_path)
            for photo_id, relative_path in rows
        }
        for processed, future in enumerate(as_completed(futures), start=1):
            photo_id, relative_path = futures[future]
            try:
                place_result = future.result()
            except OSError as exc:
                # Deleted/moved since it was scanned — leave it for a normal scan.
                logger.warning(f"could not read {relative_path}: {exc}")
                missing += 1
            else:
                save_places(conn, photo_id, place_result)
                conn.commit()
                if not place_result[2]:
                    failed += 1
                elif place_result[1]:
                    with_places += 1
            if processed % PROGRESS_EVERY == 0 or processed == len(rows):
                logger.info(f"progress: {processed}/{len(rows)} (with places={with_places} lookup failed={failed} unreadable={missing})")
    logger.info(f"done: {with_places} photo(s) tagged with places, {failed} lookup failure(s), {missing} unreadable")


def main():
    args = parse_args()

    conn = sqlite3.connect(args.db)
    conn.executescript(SCHEMA_SQL)
    ensure_face_box_columns(conn)
    ensure_rotation_column(conn)
    ensure_place_columns(conn)

    if args.places_only:
        run_places_only(conn, args)
        conn.close()
        return

    existing = load_existing(conn)
    logger.info(f"loaded {len(existing)} existing photo record(s) from {args.db}")

    only_paths = None
    if args.only_unresolved:
        only_paths = load_unresolved_paths(conn)
        logger.info(f"--only-unresolved: restricting to {len(only_paths)} photo(s) with a currently-unrecognized face")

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
        futures = {pool.submit(classify_photo, full_path): (full_path, relative_path, stat) for full_path, relative_path, stat in candidates}
        for future in as_completed(futures):
            full_path, relative_path, stat = futures[future]
            try:
                analyze_result, classify_result, rotation_applied, place_result = future.result()
                tags = build_tags(analyze_result, classify_result)
                save_result(conn, relative_path, full_path.name, stat, "ok", None, tags, rotation_applied, place_result)
                new_count += 1
            except Exception as exc:
                logger.warning(f"failed to classify {relative_path}: {exc}")
                try:
                    save_result(conn, relative_path, full_path.name, stat, "error", str(exc), [])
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
