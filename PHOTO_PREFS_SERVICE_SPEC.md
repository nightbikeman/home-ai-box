# Spec: photo-prefs-service

Written by the `photo_slideshow` session (`/home/steve/src/photos`) for this
repo's session to implement — not built here, just handed off with
everything needed to build it. Seed data lives locally at
`seed_data/photo_prefs_seed.json` (gitignored, not in the repo; see below).

## Why

`photo_slideshow`'s kiosk app (and, in future, other clients — a second
kiosk, the standalone web viewer) lets a person, while browsing, correct a
photo's rotation (manual `r` key, or an automatic best-guess via this box's
own `orientation-service`), hide a photo permanently (`x` key), and tracks
which photos `orientation-service` has already been asked about (so it's
only ever asked once per photo, ever). Today this is a local JSON file per
client (`~/.cache/photo-slideshow/photo-prefs.json` on kiwi) — real,
already-accumulated data, not a toy: kiwi alone has 1000+ rotations, 100+
hidden photos, and 13000+ "already asked" records from real usage. That data
is trapped on kiwi; it isn't visible to the web viewer, and any future
second kiosk starts from nothing.

This service centralizes it: one shared source of truth on fedora, the same
way `photo-library-service` already centralizes classification data for
every client to query.

## Where this fits, and what NOT to touch

This is a **new, independent service with its own database** — do not add
these fields to `photo_library.db` or touch `photo_library_service.py`.
Three reasons:
1. `photo_library_service.py`'s own docstring states it never writes to its
   database — `photo_scan.py`/`video_scan.py` are the sole writers. This
   service is the opposite: writes are its whole purpose (a client sets a
   rotation or hides a photo interactively, live, not via a batch scan).
2. `photos`/`videos` already have a `rotation_degrees` column, but it means
   something different: a one-time correction `photo_scan.py`/
   `video_scan.py` apply at scan time (via `orientation-service`, confidence
   ≥ 0.9) when EXIF is missing or ambiguous. Ours is a live, user-facing
   value that can change at any time (a manual `r` press always wins over
   an automatic guess) and needs its own "not yet decided" vs "checked,
   nothing to apply" distinction that the scan-time column has no concept
   of.
3. Keeping them separate means this service can be redeployed, wiped, or
   restored independently of a full rescan.

Follow this repo's usual per-service independence: its own flat `.py` file,
its own SQLite file, its own dedicated system user, no shared code with
`photo_library_service.py` even where the shape rhymes (see that file's own
comments about duplicating schema/constants by hand rather than sharing —
same idea here).

## Service

- **Name**: `photo-prefs-service` (matches `photo-library-service`'s
  naming).
- **Port**: **8098** — the next free port after `laya-service` (8097). No
  service is currently on it (checked live via `ps aux` on fedora at spec
  time).
- **File**: `photo_prefs_service.py`, `app = FastAPI()`, run via
  `uvicorn photo_prefs_service:app --host 0.0.0.0 --port 8098`, same as
  every other service here.
- **CORS/auth**: `CORSMiddleware(allow_origins=["*"])`, no auth — same
  trusted-LAN posture as everything else on this box, including
  `image_service.py`'s `/enroll` (today's only other *write* endpoint, so
  there's already precedent for a mutating endpoint with this posture).

## Data model

SQLite, own file `photo_prefs.db` colocated with the script (same pattern as
`photo_library_service.py`'s `DB_PATH = Path(__file__).parent / "..."`):

```sql
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS prefs (
    relative_path    TEXT PRIMARY KEY,
    rotation_degrees INTEGER,                   -- NULL = no override; else 0/90/180/270 (clockwise, to display upright)
    hidden           INTEGER NOT NULL DEFAULT 0, -- 0/1
    oriented         INTEGER NOT NULL DEFAULT 0, -- 0/1 - orientation-service already consulted for this path
    updated_at       TEXT NOT NULL               -- ISO 8601, set on every upsert
);
```

A row only needs to exist once at least one field is non-default — don't
pre-populate rows for the whole library.

**Path key**: `relative_path`, in the exact same scheme as
`photo_library_service.relative_path` — relative to `photos_root`
(`/home2/steve`), e.g. `Pictures/2014/05/04/IMG_0052.JPG`. Confirmed
already aligned: kiwi's `photo_slideshow` client runs in "remote-library"
mode against this box's resize service (`--root /home2/steve`, the same
root `photos_root` uses), so its own locally-cached path strings are
*already* exactly this relative-path scheme — zero translation needed for
the seed data below, and no new path-mapping logic needed on either side.

## Endpoints

Shaped to closely match the *current* local JSON file
(`{"rotations": {...}, "hidden": [...], "oriented": [...]}`), so that when
`photo_slideshow` eventually migrates from its local file to this service
(a separate, later piece of work — not happening yet), swapping its
`prefs.py` module for HTTP calls is close to a drop-in change.

- **`GET /prefs`** → every non-default row, bulk:
  ```json
  {
    "rotations": {"<relative_path>": <int 0|90|180|270>, "...": "..."},
    "hidden": ["<relative_path>", "..."],
    "oriented": ["<relative_path>", "..."]
  }
  ```
  No pagination — bounded by library size (order 57k photos max; today's
  real data is ~740KB as JSON, see seed file). Same "one big response, no
  paging" precedent as the resize service's own `/index`.

- **`GET /prefs/{relative_path}`** → one row:
  `{"rotation_degrees": int|null, "hidden": bool, "oriented": bool}`
  (all defaults if the path has no row - not a 404). Nice for the
  playground tester tab's "try it out" flow, same granularity every other
  service's tab operates at.

- **`PATCH /prefs/{relative_path}`** — partial upsert. Body may include any
  subset of `{"rotation_degrees": int|null, "hidden": bool, "oriented": bool}`;
  only the given fields change; creates the row if absent. One flexible
  endpoint rather than three separate ones, since a client sets these
  independently from three different triggers (manual rotate, hide, an
  orientation guess resolving) and shouldn't have to fetch-then-merge
  client-side to change just one field.

- **`DELETE /prefs/{relative_path}`** — clears a row entirely (full reset:
  un-hide, un-rotate, un-mark-oriented). Not used by any client today, but
  cheap to add now and unblocks a future "undo hide" feature in the kiosk
  without another spec round.

- **`POST /prefs/import`** — bulk upsert, body identical in shape to
  `GET /prefs`'s response. Every entry present is upserted (rows not
  mentioned are left alone - this is a merge, not a replace-everything
  operation). Used once, right after this service first comes up, to load
  `seed_data/photo_prefs_seed.json` (see below). Also generally useful for
  any future bulk restore.

## Seed data

`seed_data/photo_prefs_seed.json` (local only and gitignored, since it holds real personal
photo paths; written by the
`photo_slideshow` session) is kiwi's real, already-accumulated preference
data as of today — not test/sample data. Shape matches `GET /prefs`'s
response exactly, so it can be handed straight to `POST /prefs/import` with
no transformation. Contents at write time:

- 1068 rotation overrides (mostly 90°/180°/270°, real corrections from
  actual browsing).
- 132 hidden photos.
- 13,158 paths orientation-service has already been asked about.

One cleanup already applied before writing this file: a small number of
paths (28, historical bookkeeping residue, not an ongoing issue) that
appeared in both `hidden` and `oriented` had their `oriented` membership
dropped — a hidden photo's orientation-checked status is moot since it's
never shown again. `rotations`/`hidden` had zero overlap to begin with.

Once this service is deployed and `POST /prefs/import` is called once with
this file's contents, kiwi's local file remains the live source until
`photo_slideshow` itself is migrated to call this service instead (a
separate follow-up task, not part of this spec) - so this seed load doesn't
need to be repeated or kept in sync in the meantime, it's a one-time
historical import.

## Deployment

Same pattern as every other service in `ansible/backend.yml`:

1. `photo_prefs_service_user: photo-prefs-service`,
   `photo_prefs_service_dir: /opt/photo-prefs-service`,
   `photo_prefs_port: 8098` vars, added alongside the existing ones.
2. Directory + dedicated system user (add to the existing loop that creates
   every service user).
3. Pip deps: `fastapi`, `uvicorn[standard]` (no ML deps needed - unlike most
   of this repo's other services, this one only touches SQLite).
4. Copy `photo_prefs_service.py`.
5. New `ansible/templates/photo-prefs-service.service.j2`, modeled on
   `photo-library-service.service.j2`'s shape:
   ```
   ExecStart=/usr/bin/python3 -m uvicorn photo_prefs_service:app --host 0.0.0.0 --port {{ photo_prefs_port }}
   Restart=always
   User={{ photo_prefs_service_user }}
   Group={{ photo_prefs_service_user }}
   ```
   Note: `photo-library-service.service.j2`'s `UMask=0002` exists there to
   fix a cross-process group-write race against a *separate* writer
   (`photo_scan.py`, run as `steve`). This service is the sole writer to
   its own DB, so that special UMask isn't needed here - plain defaults are
   fine.
6. Add a row to `CLAUDE.md`'s services table and a section to
   `openapi.yaml`, matching the existing entries' format and level of
   detail.

## Verification once built

- `curl -s http://192.168.1.109:8098/prefs` returns `{"rotations": {}, "hidden": [], "oriented": []}` before import.
- `curl -s -X POST http://192.168.1.109:8098/prefs/import -H 'Content-Type: application/json' --data-binary @seed_data/photo_prefs_seed.json` imports the seed data; `GET /prefs` afterward matches the seed file's counts (1068/132/13158).
- `curl -s -X PATCH http://192.168.1.109:8098/prefs/some/test/path.jpg -H 'Content-Type: application/json' -d '{"hidden": true}'` then `GET /prefs/some/test/path.jpg` reflects it; `DELETE` clears it back to defaults.
- Add a tab to `services_playground.html` alongside the others, same
  drag-and-drop-or-fetch style as the closest existing tab.

## Later additions (not part of the original handoff)

- **`location` / `description`** — two nullable free-text columns on
  `prefs`, user-entered per photo. Exposed on every per-path response,
  settable via `PATCH` (explicit `null` clears; blank strings are stored as
  `null`; max 2000 chars), and as optional `locations`/`descriptions`
  (`{relative_path: text}`) maps in `GET /prefs` and `POST /prefs/import`.
  Existing DBs are migrated in place (`ALTER TABLE ... ADD COLUMN`) on first
  connection. Purely additive — existing keys are unchanged, so a client
  built against the shape above keeps working.
- **`date`** — one more nullable TEXT column, user-entered, in
  partial-precision ISO 8601 (`"YYYY"`, `"YYYY-MM"` or `"YYYY-MM-DD"`,
  whichever is actually known — never padded out to a full date).
  Validated as a real calendar value (422 otherwise); same null/blank
  clearing as `location`/`description`; bulk map `dates`. Migrated in the
  same way.
