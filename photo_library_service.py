"""
Photo/video library query service — read-only lookup over photo_scan.py's
and video_scan.py's classified-media database, so a slideshow (or any other
client) can ask for photos or videos matching a "category": a Places365
scene label, a COCO object class, or an enrolled face name. The reserved
category "face"/"faces" matches any detected face regardless of whether it
was recognized — deliberately distinct from querying a specific enrolled
name, and from YOLO's generic "person" object class (a full-body box that
can fire with no visible face). The reserved category
"unknown_face"/"unknown_faces" narrows that further to faces with no
recognized name (label IS NULL as of the last scan) — the candidate feed
for face_review.html's enrollment workflow (photos only today).
IGNORED_FACE_NAME is excluded from every /categories-style and literal
category lookup, for both photos and videos — see its own comment below.

    GET /photos?category=<name>&limit=<n>&offset=<n>&random=<bool>
        -> {"photos": [{"path", "filename"}, ...], "count": <n returned this page>}

    GET /categories
        -> {"scene":  [{"label", "count"}, ...],
            "object": [{"label", "count"}, ...],
            "face":   [{"label", "count"}, ...],   # label=null = unrecognized face
            "area":   [{"label", "designation", "count"}, ...],
            "hill":   [{"label", "count"}, ...]}

    GET /videos?category=<name>&limit=<n>&offset=<n>&random=<bool>
        -> {"videos": [{"path", "filename"}, ...], "count": <n returned this page>}
        Same reserved category values as /photos. A video's tags are the
        union of every classified frame's tags (see video_scan.py) — one
        video with a face recognized in only one of its sampled frames
        still matches that person's name here, same as /photos matching on
        a single detection.

    GET /video-categories
        -> same shape as /categories, over video_tags instead of tags.

    GET /photos/faces?path=<relative_path>
        -> {"faces": [{"label", "confidence", "box": [x1,y1,x2,y2] | null}, ...]}
        Every face tag recorded for that one photo (label nullable, same as
        /categories' unresolved-face rows) — 404 if the path isn't a known
        photo, {"faces": []} (not an error) if it's known but has none.
        "box" is image_service.py's own /analyze [x1,y1,x2,y2] shape,
        recorded at scan time by photo_scan.py (see its build_tags) — null
        for a photo scanned before that started, since ALTER TABLE doesn't
        retroactively compute anything for already-written rows. Photos
        only — a video's tags are merged across several sampled frames
        (see video_scan.py's build_video_tags), which discards which frame
        a face came from, so a single stored position per video person
        would be misleading; not recorded there.

Photos also match on place: photo_scan.py looks up each photo's EXIF GPS in
place-service and records the containing protected area(s) and nearest hill
in the places table — so category=Exmoor or category=Ben Nevis [Beinn
Nibheis] works too, as does a designation (national_park,
national_landscape, national_scenic_area) for any photo in one of those.
/categories reports these under "area" and "hill". Photos only — video_scan.py
doesn't read GPS.

Both /photos+/categories and /videos+/video-categories share the same
underlying query shape (see _query_media/_query_categories below) — photos
and videos are still two separate table pairs (photos/tags vs
videos/video_tags), not a unified schema, so this refactor is pure
code-sharing, not a data model change.

This service never writes to the database — photo_scan.py/video_scan.py
(run manually, see their own docstrings) are the sole writers. Runs on the
Fedora inference box alongside the other tool/backend services (see
ansible/backend.yml).

Run with:
    uvicorn photo_library_service:app --host 0.0.0.0 --port 8095
"""

import logging
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("photo-library-service")

app = FastAPI()
# LAN-trust, no-auth model throughout this project — open CORS so a
# browser-based test page can call this cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = Path(__file__).parent / "photo_library.db"
DEFAULT_LIMIT = 50
MAX_LIMIT = 500

# face_review.html enrolls a face it's told to permanently ignore under this
# reserved name in image_service.py's known_faces (see its own
# IGNORE_SENTINEL_NAME) so live /analyze recognizes and skips it from then
# on. That's independent of this database — but if photo_scan.py ever
# rescans one of those files, it would write this name into tags.label like
# any other recognized name, and it would otherwise leak out here as if it
# were a real, browsable person. Excluded below from both endpoints.
# Duplicated by hand rather than shared, per this repo's convention of
# independent single-file services (same as SCHEMA_SQL below) — keep the two
# strings in sync if either changes.
IGNORED_FACE_NAME = "_ignored"

# Mirrors photo_scan.py's schema exactly (duplicated rather than shared, per
# this repo's convention of independent single-file services). CREATE TABLE
# IF NOT EXISTS so this service works even before the scanner has ever run
# — queries just return nothing rather than erroring.
SCHEMA_SQL = """
PRAGMA journal_mode = WAL;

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

-- Mirrors video_scan.py's schema exactly (same duplication convention as
-- the photos/tags half above) — a separate table pair, not an ALTER to the
-- photos table, so this never touches the existing photo data/schema.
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


def ensure_face_box_columns(conn):
    """tags already has ~140k+ rows in production, so unlike everything
    else in SCHEMA_SQL this can't be a plain CREATE TABLE IF NOT EXISTS —
    needs an idempotent ALTER TABLE instead. Duplicated from photo_scan.py
    (the actual writer of these columns) per this repo's per-service
    duplication convention — this service never writes, but needs a
    matching schema to read them."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(tags)")}
    for col in ("box_x1", "box_y1", "box_x2", "box_y2"):
        if col not in existing:
            conn.execute(f"ALTER TABLE tags ADD COLUMN {col} REAL")


def ensure_rotation_columns(conn):
    """Duplicated from photo_scan.py/video_scan.py's ensure_rotation_column
    (the actual writers of this column) per this repo's per-service
    duplication convention — this service never writes it, but needs a
    matching schema to read it if a future endpoint ever exposes it."""
    for table in ("photos", "videos"):
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if "rotation_degrees" not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN rotation_degrees INTEGER")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA_SQL)
    ensure_face_box_columns(conn)
    ensure_rotation_columns(conn)
    return conn


def _query_media(table, tag_table, id_col, category, limit, offset, random, with_places=False):
    """Shared shape behind /photos and /videos — table/tag_table/id_col are
    internal constants (never request input), so the same "safe to
    interpolate" justification already used for order_clause applies to
    them too. with_places (photos only) also matches the places table, as a
    UNION rather than a join so a photo with places but no tags still
    matches."""
    q = category.strip().lower()
    # ORDER BY can't be a bound parameter — safe here since it's only ever
    # one of two fixed literal strings, never derived from request input.
    order_clause = "RANDOM()" if random else "m.relative_path"
    # Reserved values, checked before falling back to a literal label match:
    # "face"/"faces" = any detected face regardless of recognition;
    # "unknown_face"/"unknown_faces" = detected but not recognized (label IS
    # NULL) — narrower than the first, used to feed face_review.html.
    tag_sql = f"""
        SELECT m.relative_path, m.filename
        FROM {table} m
        JOIN {tag_table} t ON t.{id_col} = m.id
        WHERE m.status = 'ok'
          AND ( (:q IN ('unknown_face', 'unknown_faces') AND t.tag_type = 'face' AND t.label IS NULL)
                OR (:q IN ('face', 'faces') AND t.tag_type = 'face')
                OR (:q NOT IN ('face', 'faces', 'unknown_face', 'unknown_faces', :ignored)
                    AND LOWER(t.label) = :q) )
    """
    place_sql = """
        UNION
        SELECT m.relative_path, m.filename
        FROM photos m
        JOIN places pl ON pl.photo_id = m.id
        WHERE m.status = 'ok' AND (LOWER(pl.label) = :q OR pl.designation = :q)
    """ if with_places else ""
    sql = f"""
        SELECT DISTINCT relative_path, filename FROM ({tag_sql} {place_sql}) m
        ORDER BY {order_clause}
        LIMIT :limit OFFSET :offset
    """
    conn = get_connection()
    try:
        rows = conn.execute(
            sql, {"q": q, "limit": limit, "offset": offset, "ignored": IGNORED_FACE_NAME}
        ).fetchall()
    finally:
        conn.close()
    items = [{"path": path, "filename": filename} for path, filename in rows]
    logger.info(
        f"[{table}] category={q!r} limit={limit} offset={offset} random={random} -> {len(items)} result(s)"
    )
    return items


def _query_categories(tag_table, id_col):
    conn = get_connection()
    try:
        rows = conn.execute(
            f"""
            SELECT tag_type, label, COUNT(DISTINCT {id_col}) AS count
            FROM {tag_table}
            -- Written to stay true (not SQL NULL) when label IS NULL, unlike
            -- "NOT (tag_type = 'face' AND label = :ignored)" — that form
            -- evaluates to NULL (dropping the row) whenever label IS NULL,
            -- which silently hid every unresolved-face count too. Confirmed
            -- live: /categories lost its "label: null" row entirely with
            -- that version before this fix.
            WHERE tag_type != 'face' OR label IS NULL OR label != :ignored
            GROUP BY tag_type, label
            ORDER BY tag_type, count DESC
            """,
            {"ignored": IGNORED_FACE_NAME},
        ).fetchall()
    finally:
        conn.close()
    result = {"scene": [], "object": [], "face": []}
    for tag_type, label, count in rows:
        result[tag_type].append({"label": label, "count": count})
    return result


def _query_place_categories():
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT place_type, label, designation, COUNT(DISTINCT photo_id) AS count
            FROM places
            GROUP BY place_type, label, designation
            ORDER BY place_type, count DESC
            """
        ).fetchall()
    finally:
        conn.close()
    result = {"area": [], "hill": []}
    for place_type, label, designation, count in rows:
        entry = {"label": label, "count": count}
        if place_type == "area":
            entry["designation"] = designation
        result[place_type].append(entry)
    return result


@app.get("/photos")
def get_photos(
    category: str = Query(..., min_length=1),
    limit: int = Query(DEFAULT_LIMIT, ge=1, le=MAX_LIMIT),
    offset: int = Query(0, ge=0),
    random: bool = Query(False),
):
    photos = _query_media("photos", "tags", "photo_id", category, limit, offset, random, with_places=True)
    return {"photos": photos, "count": len(photos)}


@app.get("/photos/faces")
def get_photo_faces(path: str = Query(..., min_length=1)):
    conn = get_connection()
    try:
        photo_row = conn.execute("SELECT id FROM photos WHERE relative_path = ?", (path,)).fetchone()
        if photo_row is None:
            raise HTTPException(404, f"no photo recorded for {path!r}")
        rows = conn.execute(
            """
            SELECT label, confidence, box_x1, box_y1, box_x2, box_y2
            FROM tags
            WHERE photo_id = ? AND tag_type = 'face'
            """,
            (photo_row[0],),
        ).fetchall()
    finally:
        conn.close()
    faces = [
        {"label": label, "confidence": confidence, "box": [x1, y1, x2, y2] if x1 is not None else None}
        for label, confidence, x1, y1, x2, y2 in rows
    ]
    return {"faces": faces}


@app.get("/categories")
def get_categories():
    return {**_query_categories("tags", "photo_id"), **_query_place_categories()}


@app.get("/videos")
def get_videos(
    category: str = Query(..., min_length=1),
    limit: int = Query(DEFAULT_LIMIT, ge=1, le=MAX_LIMIT),
    offset: int = Query(0, ge=0),
    random: bool = Query(False),
):
    videos = _query_media("videos", "video_tags", "video_id", category, limit, offset, random)
    return {"videos": videos, "count": len(videos)}


@app.get("/video-categories")
def get_video_categories():
    return _query_categories("video_tags", "video_id")
