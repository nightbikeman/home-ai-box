"""
photo-prefs-service — centralizes photo_slideshow's per-photo rotation/
hidden/orientation-checked preferences, previously trapped in a local JSON
file per client (kiwi's own ~/.cache/photo-slideshow/photo-prefs.json). See
PHOTO_PREFS_SERVICE_SPEC.md at the repo root for the full design rationale —
written by a peer session working on the separate photo_slideshow project,
handed off and implemented here. Also holds two user-entered free-text
fields per photo, location and description (a later addition, not in the
original spec).

Deliberately independent of photo_library_service.py/photo_library.db (see
the spec's "Where this fits" section for why): its own file, own SQLite DB,
own dedicated system user, same per-service duplication convention as every
other service here — this service is also the only one whose whole purpose
is live writes (a client sets a rotation or hides a photo interactively),
unlike photo_library_service.py, which never writes.

    GET /prefs
        -> {"rotations": {<relative_path>: <int 0/90/180/270>, ...},
            "hidden": [<relative_path>, ...],
            "oriented": [<relative_path>, ...],
            "locations": {<relative_path>: <str>, ...},
            "descriptions": {<relative_path>: <str>, ...},
            "dates": {<relative_path>: <str>, ...}}
        Every non-default row, bulk — no pagination (bounded by library
        size, same "one big response" precedent as the resize service's own
        /index).

    GET /prefs/{relative_path}
        -> {"rotation_degrees": int|null, "hidden": bool, "oriented": bool,
            "location": str|null, "description": str|null,
            "date": str|null}
        All defaults if the path has no row — not a 404.

    PATCH /prefs/{relative_path}
        Body: any subset of the GET /prefs/{relative_path} fields.
        Partial upsert — only given fields change; creates the row if
        absent. location/description are whitespace-stripped, and a blank
        string is stored as null (same as clearing it), capped at
        MAX_TEXT_CHARS. date is a partial-precision ISO 8601 date — "YYYY",
        "YYYY-MM" or "YYYY-MM-DD", whichever the person actually knows —
        validated as a real calendar value (422 otherwise), same blank/null
        clearing as the text fields.

    DELETE /prefs/{relative_path}
        Clears a row entirely (full reset to defaults).

    POST /prefs/import
        Body: same shape as GET /prefs's response (locations/descriptions/
        dates optional). Bulk upsert, one path at
        a time — a path's fields not mentioned for it in this call are left
        as they already were (or default, if new), same partial-update
        semantics as PATCH, just applied to many paths in one call. Used
        once to load seed_data/photo_prefs_seed.json, and generally useful
        for any future bulk restore.

Run with:
    uvicorn photo_prefs_service:app --host 0.0.0.0 --port 8098
"""

import logging
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import AfterValidator, BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("photo-prefs-service")

app = FastAPI()
# LAN-trust, no-auth model throughout this project — open CORS so a
# browser-based test page can call this cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = Path(__file__).parent / "photo_prefs.db"

# Bounds location/description so GET /prefs's one-big-response stays sane.
MAX_TEXT_CHARS = 2000

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS prefs (
    relative_path    TEXT PRIMARY KEY,
    rotation_degrees INTEGER,                    -- NULL = no override; else 0/90/180/270 (clockwise, to display upright)
    hidden           INTEGER NOT NULL DEFAULT 0,  -- 0/1
    oriented         INTEGER NOT NULL DEFAULT 0,  -- 0/1 - orientation-service already consulted for this path
    updated_at       TEXT NOT NULL,               -- ISO 8601, set on every upsert
    location         TEXT,                        -- NULL = unset; free text
    description      TEXT,                        -- NULL = unset; free text
    date             TEXT                         -- NULL = unset; "YYYY" | "YYYY-MM" | "YYYY-MM-DD"
);
"""

# Columns added after the original schema shipped — CREATE TABLE IF NOT
# EXISTS won't add them to an already-existing (seeded) DB, so _migrate()
# ALTERs in whichever are missing.
ADDED_COLUMNS = {"location": "TEXT", "description": "TEXT", "date": "TEXT"}

FIELDS = ("rotation_degrees", "hidden", "oriented", "location", "description", "date")
DEFAULT_ITEM = {
    "rotation_degrees": None,
    "hidden": False,
    "oriented": False,
    "location": None,
    "description": None,
    "date": None,
}

# Partial-precision ISO 8601: a person may only know the year, or year and
# month. Stored as given (no invented "-01-01"), which also sorts correctly
# as a plain string ("2014" < "2014-05" < "2014-05-04").
PARTIAL_DATE_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")
PARTIAL_DATE_FORMATS = {4: "%Y", 7: "%Y-%m", 10: "%Y-%m-%d"}


def _migrate(conn):
    existing = {row[1] for row in conn.execute("PRAGMA table_info(prefs)")}
    for column, column_type in ADDED_COLUMNS.items():
        if column not in existing:
            try:
                conn.execute(f"ALTER TABLE prefs ADD COLUMN {column} {column_type}")
                logger.info(f"Migrated prefs table: added column {column}")
            except sqlite3.OperationalError as e:
                # Sync endpoints run in a threadpool, so two requests right
                # after a restart can both see the column missing — the
                # loser of that race just finds it already added.
                if "duplicate column name" not in str(e):
                    raise
    conn.commit()


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA_SQL)
    _migrate(conn)
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = value.strip()
    return value or None


def _validate_partial_date(value: str) -> str:
    # Blank passes through — _merge_and_upsert's _normalize_text turns it
    # into null (clear), same as location/description.
    value = value.strip()
    if not value:
        return value
    if not PARTIAL_DATE_RE.match(value):
        raise ValueError("date must be YYYY, YYYY-MM or YYYY-MM-DD")
    # strptime rejects month 13, Feb 30, etc. at whatever precision was given.
    datetime.strptime(value, PARTIAL_DATE_FORMATS[len(value)])
    return value


PartialDate = Annotated[str, AfterValidator(_validate_partial_date)]


def _row_to_item(row) -> dict:
    if row is None:
        return dict(DEFAULT_ITEM)
    rotation_degrees, hidden_flag, oriented_flag, location, description, date = row
    return {
        "rotation_degrees": rotation_degrees,
        "hidden": bool(hidden_flag),
        "oriented": bool(oriented_flag),
        "location": location,
        "description": description,
        "date": date,
    }


def _fetch_item(conn, relative_path: str) -> dict:
    row = conn.execute(
        "SELECT rotation_degrees, hidden, oriented, location, description, date FROM prefs WHERE relative_path = ?",
        (relative_path,),
    ).fetchone()
    return _row_to_item(row)


def _merge_and_upsert(conn, relative_path: str, fields: dict, when: str) -> dict:
    # Read-overlay-write: only the fields given change, everything else on
    # the row is kept as it already was (or default, if new).
    item = _fetch_item(conn, relative_path)
    for name in FIELDS:
        if name in fields:
            item[name] = fields[name]
    item["hidden"] = bool(item["hidden"])
    item["oriented"] = bool(item["oriented"])
    item["location"] = _normalize_text(item["location"])
    item["description"] = _normalize_text(item["description"])
    item["date"] = _normalize_text(item["date"])
    conn.execute(
        """
        INSERT INTO prefs (relative_path, rotation_degrees, hidden, oriented, location, description, date, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(relative_path) DO UPDATE SET
            rotation_degrees = excluded.rotation_degrees,
            hidden           = excluded.hidden,
            oriented         = excluded.oriented,
            location         = excluded.location,
            description      = excluded.description,
            date             = excluded.date,
            updated_at       = excluded.updated_at
        """,
        (
            relative_path,
            item["rotation_degrees"],
            int(item["hidden"]),
            int(item["oriented"]),
            item["location"],
            item["description"],
            item["date"],
            when,
        ),
    )
    return item


class PrefsPatch(BaseModel):
    rotation_degrees: Optional[int] = None
    hidden: Optional[bool] = None
    oriented: Optional[bool] = None
    location: Optional[str] = Field(None, max_length=MAX_TEXT_CHARS)
    description: Optional[str] = Field(None, max_length=MAX_TEXT_CHARS)
    date: Optional[PartialDate] = None


class PrefsImport(BaseModel):
    rotations: Dict[str, int] = {}
    hidden: List[str] = []
    oriented: List[str] = []
    locations: Dict[str, Annotated[str, Field(max_length=MAX_TEXT_CHARS)]] = {}
    descriptions: Dict[str, Annotated[str, Field(max_length=MAX_TEXT_CHARS)]] = {}
    dates: Dict[str, PartialDate] = {}


@app.get("/prefs")
def get_all_prefs():
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT relative_path, rotation_degrees, hidden, oriented, location, description, date FROM prefs"
        ).fetchall()
    finally:
        conn.close()
    rotations, hidden, oriented, locations, descriptions, dates = {}, [], [], {}, {}, {}
    for path, rotation_degrees, hidden_flag, oriented_flag, location, description, date in rows:
        if rotation_degrees is not None:
            rotations[path] = rotation_degrees
        if hidden_flag:
            hidden.append(path)
        if oriented_flag:
            oriented.append(path)
        if location is not None:
            locations[path] = location
        if description is not None:
            descriptions[path] = description
        if date is not None:
            dates[path] = date
    return {
        "rotations": rotations,
        "hidden": hidden,
        "oriented": oriented,
        "locations": locations,
        "descriptions": descriptions,
        "dates": dates,
    }


@app.get("/prefs/{relative_path:path}")
def get_one_pref(relative_path: str):
    conn = get_connection()
    try:
        return _fetch_item(conn, relative_path)
    finally:
        conn.close()


@app.patch("/prefs/{relative_path:path}")
def patch_pref(relative_path: str, patch: PrefsPatch):
    # exclude_unset (not exclude_none) so an explicit `"rotation_degrees":
    # null` (or location/description/date null) in the body still means "clear
    # it", distinct from omitting the field entirely, which means "leave it
    # alone".
    updates = patch.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(400, "no fields provided")

    conn = get_connection()
    try:
        item = _merge_and_upsert(conn, relative_path, updates, _now())
        conn.commit()
    finally:
        conn.close()
    return item


@app.delete("/prefs/{relative_path:path}")
def delete_pref(relative_path: str):
    conn = get_connection()
    try:
        conn.execute("DELETE FROM prefs WHERE relative_path = ?", (relative_path,))
        conn.commit()
    finally:
        conn.close()
    return dict(DEFAULT_ITEM)


@app.post("/prefs/import")
def import_prefs(payload: PrefsImport):
    # Collate per-path first: a path can appear in any combination of
    # rotations/hidden/oriented/locations/descriptions/dates in the same
    # call, and
    # each is an independent field on the same row — a plain per-collection
    # loop would upsert the same row several times, clobbering an earlier
    # field in this same call with that later upsert's stale/default read
    # of it.
    per_path: Dict[str, dict] = {}
    for path, degrees in payload.rotations.items():
        per_path.setdefault(path, {})["rotation_degrees"] = degrees
    for path in payload.hidden:
        per_path.setdefault(path, {})["hidden"] = True
    for path in payload.oriented:
        per_path.setdefault(path, {})["oriented"] = True
    for path, location in payload.locations.items():
        per_path.setdefault(path, {})["location"] = location
    for path, description in payload.descriptions.items():
        per_path.setdefault(path, {})["description"] = description
    for path, date in payload.dates.items():
        per_path.setdefault(path, {})["date"] = date

    when = _now()
    conn = get_connection()
    try:
        for path, fields in per_path.items():
            _merge_and_upsert(conn, path, fields, when)
        conn.commit()
    finally:
        conn.close()
    logger.info(f"Imported/merged {len(per_path)} path(s)")
    return {"imported": len(per_path)}
