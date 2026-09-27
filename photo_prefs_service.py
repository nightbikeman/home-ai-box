"""
photo-prefs-service — centralizes photo_slideshow's per-photo rotation/
hidden/orientation-checked preferences, previously trapped in a local JSON
file per client (kiwi's own ~/.cache/photo-slideshow/photo-prefs.json). See
PHOTO_PREFS_SERVICE_SPEC.md at the repo root for the full design rationale —
written by a peer session working on the separate photo_slideshow project,
handed off and implemented here.

Deliberately independent of photo_library_service.py/photo_library.db (see
the spec's "Where this fits" section for why): its own file, own SQLite DB,
own dedicated system user, same per-service duplication convention as every
other service here — this service is also the only one whose whole purpose
is live writes (a client sets a rotation or hides a photo interactively),
unlike photo_library_service.py, which never writes.

    GET /prefs
        -> {"rotations": {<relative_path>: <int 0/90/180/270>, ...},
            "hidden": [<relative_path>, ...],
            "oriented": [<relative_path>, ...]}
        Every non-default row, bulk — no pagination (bounded by library
        size, same "one big response" precedent as the resize service's own
        /index).

    GET /prefs/{relative_path}
        -> {"rotation_degrees": int|null, "hidden": bool, "oriented": bool}
        All defaults if the path has no row — not a 404.

    PATCH /prefs/{relative_path}
        Body: any subset of
        {"rotation_degrees": int|null, "hidden": bool, "oriented": bool}.
        Partial upsert — only given fields change; creates the row if
        absent.

    DELETE /prefs/{relative_path}
        Clears a row entirely (full reset to defaults).

    POST /prefs/import
        Body: same shape as GET /prefs's response. Bulk upsert, one path at
        a time — a path's fields not mentioned for it in this call are left
        as they already were (or default, if new), same partial-update
        semantics as PATCH, just applied to many paths in one call. Used
        once to load seed_data/photo_prefs_seed.json, and generally useful
        for any future bulk restore.

Run with:
    uvicorn photo_prefs_service:app --host 0.0.0.0 --port 8098
"""

import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS prefs (
    relative_path    TEXT PRIMARY KEY,
    rotation_degrees INTEGER,                    -- NULL = no override; else 0/90/180/270 (clockwise, to display upright)
    hidden           INTEGER NOT NULL DEFAULT 0,  -- 0/1
    oriented         INTEGER NOT NULL DEFAULT 0,  -- 0/1 - orientation-service already consulted for this path
    updated_at       TEXT NOT NULL                -- ISO 8601, set on every upsert
);
"""


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA_SQL)
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _upsert_row(conn, relative_path: str, rotation_degrees, hidden: bool, oriented: bool, when: str):
    conn.execute(
        """
        INSERT INTO prefs (relative_path, rotation_degrees, hidden, oriented, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(relative_path) DO UPDATE SET
            rotation_degrees = excluded.rotation_degrees,
            hidden           = excluded.hidden,
            oriented         = excluded.oriented,
            updated_at       = excluded.updated_at
        """,
        (relative_path, rotation_degrees, int(hidden), int(oriented), when),
    )


class PrefsPatch(BaseModel):
    rotation_degrees: Optional[int] = None
    hidden: Optional[bool] = None
    oriented: Optional[bool] = None


class PrefsImport(BaseModel):
    rotations: Dict[str, int] = {}
    hidden: List[str] = []
    oriented: List[str] = []


@app.get("/prefs")
def get_all_prefs():
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT relative_path, rotation_degrees, hidden, oriented FROM prefs"
        ).fetchall()
    finally:
        conn.close()
    rotations, hidden, oriented = {}, [], []
    for path, rotation_degrees, hidden_flag, oriented_flag in rows:
        if rotation_degrees is not None:
            rotations[path] = rotation_degrees
        if hidden_flag:
            hidden.append(path)
        if oriented_flag:
            oriented.append(path)
    return {"rotations": rotations, "hidden": hidden, "oriented": oriented}


@app.get("/prefs/{relative_path:path}")
def get_one_pref(relative_path: str):
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT rotation_degrees, hidden, oriented FROM prefs WHERE relative_path = ?",
            (relative_path,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return {"rotation_degrees": None, "hidden": False, "oriented": False}
    rotation_degrees, hidden_flag, oriented_flag = row
    return {"rotation_degrees": rotation_degrees, "hidden": bool(hidden_flag), "oriented": bool(oriented_flag)}


@app.patch("/prefs/{relative_path:path}")
def patch_pref(relative_path: str, patch: PrefsPatch):
    # exclude_unset (not exclude_none) so an explicit `"rotation_degrees":
    # null` in the body still means "clear the override", distinct from
    # omitting the field entirely, which means "leave it alone".
    updates = patch.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(400, "no fields provided")

    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT rotation_degrees, hidden, oriented FROM prefs WHERE relative_path = ?",
            (relative_path,),
        ).fetchone()
        rotation_degrees = row[0] if row else None
        hidden = bool(row[1]) if row else False
        oriented = bool(row[2]) if row else False

        if "rotation_degrees" in updates:
            rotation_degrees = updates["rotation_degrees"]
        if "hidden" in updates:
            hidden = bool(updates["hidden"])
        if "oriented" in updates:
            oriented = bool(updates["oriented"])

        _upsert_row(conn, relative_path, rotation_degrees, hidden, oriented, _now())
        conn.commit()
    finally:
        conn.close()
    return {"rotation_degrees": rotation_degrees, "hidden": hidden, "oriented": oriented}


@app.delete("/prefs/{relative_path:path}")
def delete_pref(relative_path: str):
    conn = get_connection()
    try:
        conn.execute("DELETE FROM prefs WHERE relative_path = ?", (relative_path,))
        conn.commit()
    finally:
        conn.close()
    return {"rotation_degrees": None, "hidden": False, "oriented": False}


@app.post("/prefs/import")
def import_prefs(payload: PrefsImport):
    # Collate per-path first: a path can appear in one, two, or all three of
    # rotations/hidden/oriented in the same call, and each is an independent
    # field on the same row — a plain per-collection loop would upsert the
    # same row 2-3 times, clobbering an earlier field in this same call with
    # that later upsert's stale/default read of it.
    per_path: Dict[str, dict] = {}
    for path, degrees in payload.rotations.items():
        per_path.setdefault(path, {})["rotation_degrees"] = degrees
    for path in payload.hidden:
        per_path.setdefault(path, {})["hidden"] = True
    for path in payload.oriented:
        per_path.setdefault(path, {})["oriented"] = True

    when = _now()
    conn = get_connection()
    try:
        for path, fields in per_path.items():
            row = conn.execute(
                "SELECT rotation_degrees, hidden, oriented FROM prefs WHERE relative_path = ?",
                (path,),
            ).fetchone()
            rotation_degrees = row[0] if row else None
            hidden = bool(row[1]) if row else False
            oriented = bool(row[2]) if row else False

            if "rotation_degrees" in fields:
                rotation_degrees = fields["rotation_degrees"]
            if "hidden" in fields:
                hidden = fields["hidden"]
            if "oriented" in fields:
                oriented = fields["oriented"]

            _upsert_row(conn, path, rotation_degrees, hidden, oriented, when)
        conn.commit()
    finally:
        conn.close()
    logger.info(f"Imported/merged {len(per_path)} path(s)")
    return {"imported": len(per_path)}
