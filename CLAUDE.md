# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Three independent systems sharing one Fedora inference box on the LAN:

1. **Voice assistant** — `voice_assistant.py`, a single-file app for a Raspberry Pi with a Google
   AIY Voice Kit. Records audio on a button press, sends it to the backend speech pipeline, speaks
   the reply back.
2. **Photo/video library** — standalone services (`image_service.py`, `scene_service.py`,
   `photo_library_service.py`) plus two manually-run scanner CLIs (`photo_scan.py`,
   `video_scan.py`) that classify a photo/video collection by object/scene/face into a shared
   SQLite database, queryable by category for something like a slideshow.
3. **Immich** — a separate, unrelated self-hosted photo/video management app
   (https://immich.app), deployed via Docker Compose. See [Immich](#immich) below.

There's no build step, no test suite, and no package manager for either — each service is a single
Python file, deployed by Ansible. `openapi.yaml` documents every HTTP service from both systems in
one combined spec.

## Running the voice assistant

```bash
export FEDORA_HOST=192.168.x.x   # LAN IP of the backend box
python3 voice_assistant.py
```

Requires `gpiozero` and `requests`, and must run on hardware with the AIY Voice Bonnet attached —
it will not run usefully off-Pi since it opens `plughw:0,0` and GPIO pins directly.

## Deployment

Two Ansible playbooks in `ansible/`, each the source of truth for its target host's state — don't
hand-edit files under `/etc` or a service's own directory directly, since the next playbook run
will overwrite them.

```bash
cd ansible
ansible-playbook -i inventory.ini playbook.yml -e fedora_host=192.168.1.109   # -> host elm (the Pi)
ansible-playbook -i inventory.ini backend.yml                                 # -> host fedora / 192.168.1.109
```

`playbook.yml` installs `voice_assistant.py` and its dependencies as a dedicated `assitant` system
user (in the `gpio`/`audio` groups), writes `FEDORA_HOST` to `/etc/voice-assistant.env`, and
installs the `voice-assistant` systemd unit. Changing `voice_assistant.py` or either template under
`ansible/templates/` and re-running restarts that service automatically.

`backend.yml` builds/deploys everything in the two sections below on the `llm_backend` inventory
group (currently just host `fedora`). Passwordless sudo is configured there. Rebuilding
llama.cpp/whisper.cpp from source (only triggered when the pinned commit in `backend.yml` actually
changes) takes several minutes and briefly stops `llama-server`/`whisper-server` — the Pi assistant
is unavailable during that window. Swapping the LLM model is decoupled from rebuilding — change
`llama_model_file`/`llama_model_url` and re-run; it's just a download + unit restart.

This box has no GPU (AMD FX-8120, AVX only, no AVX2/FMA) — everything below runs CPU-only:
llama.cpp/whisper.cpp are built with `GGML_CUDA`/`GGML_BLAS` off and `-march=native`; the
image/scene services use ONNX Runtime's `CPUExecutionProvider` specifically to avoid needing torch
at runtime. `backend_threads: 8` is used for both C++ builds and matches the thread count
llama-server/whisper-server run with.

Python deps are pip-installed system-wide (`--break-system-packages`, into
`/usr/local/lib/python3.X`), so a Fedora upgrade that bumps the system Python (3.14 → 3.15,
Dec 2026) takes every Python service down with `No module named uvicorn` until `backend.yml` is
re-run. Packages with no PyPI wheel for a brand-new CPython come from dnf instead
(`python3-onnxruntime`, `python3-scikit-image`, `python3-scipy`); the laya venv is
auto-recreated when its `pyvenv.cfg` version no longer matches. After the re-run, services that hit
systemd's start limit need `systemctl reset-failed` + `restart`. `ollama.service` and an `open-webui` container also run on
this box but are unmanaged by either playbook — left alone.

## Backend services (all on the Fedora box)

| Service | Port | Managed by | Purpose |
|---|---|---|---|
| llama-server (llama.cpp) | 8081 | systemd | Chat completions, OpenAI-compatible `/v1/chat/completions`. Serves Qwen3 1.7B; `/no_think` in `SYSTEM_PROMPT` suppresses its thinking-mode output. |
| whisper-server (whisper.cpp) | 8083 | systemd | Speech-to-text via `/inference` (not the OpenAI-style `/v1/audio/transcriptions` path). Model: `base.en-q5_1`. |
| openedai-speech | 8000 | Docker container | TTS, OpenAI-compatible `/v1/audio/speech`. Piper voices; default voice `en_US-lessac-low` mapped to `alloy`. |
| search-service (`search_service.py`) | 8090 | systemd | `GET /search?q=&n=` — DuckDuckGo web search (`ddgs`, no API key). LLM `web_search` tool. |
| weather-service (`weather_service.py`) | 8091 | systemd | `GET /weather?location=` — Open-Meteo geocoding + forecast, no API key. Defaults to Portishead. LLM `get_weather` tool. |
| map-service (`map_service.py`) | 8099 | systemd | `GET /{path}` — caching reverse proxy in front of OpenFreeMap, a free/open-source, planet-wide vector map tile API. Not wired into the LLM's tool-calling. See [Map tiles](#map-tiles) below. |
| place-service (`place_service.py`) | 8100 | systemd | `GET /place`, `/hill`, `/area`, `/status` — nearest named hill within a configurable radius (Database of British and Irish Hills) plus the national park / national landscape / national scenic area a lat/lon is inside. Called by `photo_scan.py` to tag photos from EXIF GPS; not wired into the LLM's tool-calling (the Pi has no location). See [Place lookups](#place-lookups) below. |
| image-service (`image_service.py`) | 8092 | systemd | `POST /analyze`, `/enroll`, `GET /enrollments`, `DELETE /enrollments/{name}` — YOLOv8n object detection + insightface face recognition. Not wired into the LLM's tool-calling. |
| scene-service (`scene_service.py`) | 8093 | systemd | `POST /classify` — Places365 ResNet18 scene classification, top-5 labels. Not wired into the LLM's tool-calling. |
| playground | 8094 | systemd | Static file server (stdlib `http.server`) for `services_playground.html`, `face_review.html`, and `openapi.yaml` — see [Photo/video library](#photovideo-library). |
| photo-library-service (`photo_library_service.py`) | 8095 | systemd | Read-only query API over the photo-library SQLite DB. |
| orientation-service (`orientation_service.py`) | 8096 | systemd | `POST /classify-orientation` — 0/90/180/270 rotation detection (ternaus/check_orientation, exported to ONNX). Called by `photo_scan.py`/`video_scan.py` for images/frames lacking usable EXIF. Not wired into the LLM's tool-calling. |
| laya-service (`laya_service.py` wrapping laya-serve, third-party — laya-ai.com) | 8097 | systemd | `POST /v1/systemone` — Laya AI "decision model" (ModernBERT-large, 421M, Apache-2.0), the one service on this box that needs torch (isolated in its own venv at `/opt/laya-service/venv` — every other service installs system-wide). Run via `laya_service.py`, a thin wrapper adding the same open-CORS `CORSMiddleware` every other hand-written service here uses — laya-serve's own console script ships with none, which broke `services_playground.html`'s cross-origin fetch outright. **Deployed but deliberately not wired into anything** — see [Tool calling](#tool-calling) for why. |
| photo-prefs-service (`photo_prefs_service.py`) | 8098 | systemd | `GET /prefs`, `GET/PATCH/DELETE /prefs/{path}`, `POST /prefs/import` — centralizes `photo_slideshow`'s per-photo rotation override / hidden / orientation-checked state, previously trapped in a local JSON file per client (kiwi's), plus user-entered free-text `location`/`description` and a partial-precision `date` per photo. Deliberately its own service and SQLite DB, independent of `photo_library_service.py`/`photo_library.db` — see `PHOTO_PREFS_SERVICE_SPEC.md` at the repo root (written by a peer session on the separate `photo_slideshow` project) for the full rationale. Seeded once from kiwi's real accumulated data (`seed_data/photo_prefs_seed.json`, 1068 rotations / 132 hidden / 13158 orientation-checked, 13295 unique paths) via `POST /prefs/import`. |
| immich-server (+ Postgres, Redis via Docker Compose) | 2283 | Docker Compose (Ansible-templated, `/opt/immich/docker-compose.yml`) | Self-hosted photo/video management (https://immich.app). A third, independent photo system — not integrated with `photo_library_service.py`/`photo_scan.py`. See [Immich](#immich) below. |

Each service runs as its own dedicated, unprivileged system user matching its name (e.g.
`llama-server`, `image-service`), not a shared human login. The combined OpenAPI spec is served at
`http://192.168.1.109:8094/openapi.yaml` (same origin as the playground UI, which fetches it for
its "Try it out" tab).

## Voice assistant architecture

`voice_assistant.py`'s `main()` is a single blocking loop: `record_audio()` (button-gated `arecord`
subprocess, LED on while recording) → `transcribe()` → append to `conversation` →
`stream_and_speak()` (LED blinks throughout) → spoken reply. Conversation history is a plain
in-memory list with no persistence or trimming — it grows for the lifetime of the process. The LED
(GPIO 25) is on/off/blink only, not RGB.

`stream_llm_response()` reads the chat completion as an SSE stream; `stream_and_speak()` buffers
content deltas and, at each sentence boundary (`SENTENCE_END_RE`), hands the sentence to a
background thread (`speech_worker`) via a queue, which strips markdown and speaks it — so the first
sentence starts playing while the rest of the reply is still generating.

`build_system_prompt()` is called fresh each turn (not a static constant) so the model always knows
today's date — this keeps it from guessing a stale year in search queries.

### Tool calling

Qwen3 1.7B supports OpenAI-style tool calling but won't reliably choose to call one on its own for
current-events/weather questions. The mitigations, all in `voice_assistant.py`:

- `SYSTEM_PROMPT` explicitly instructs the model to use `web_search`/`get_weather` rather than
  answer from memory.
- `FORCE_TOOL_PATTERNS` — a list of `(regex, tool_name)` pairs (weather patterns checked before the
  general current-events pattern) matched against the latest user message — is a deterministic
  backstop. Intentionally broad: a false-positive match just costs one extra tool round trip.
- When a pattern matches, the request restricts the `tools` array to just that one matched tool
  (`TOOLS_BY_NAME[forced_tool]`) with `tool_choice: "required"` — forcing a specific named tool
  while offering the full tools list is unreliable on this llama-server build, but removing every
  other tool removes the ambiguity.
- A forced round's content is never spoken, even as a fallback (`run_llm_turn(..., speak_live=False)`).
  If it doesn't produce a tool call, the content is discarded and the turn retries fully
  unconstrained (`tool_choice="auto"`, all tools available). `MAX_TOOL_ROUNDS = 3` (forced attempt,
  retry, final synthesis from any tool result).
- A failed forced round retries up to `FORCED_RETRY_LIMIT = 2` times, staying forced each time
  (never falling back to `"auto"` for a query already identified as needing a tool). If every
  attempt fails, `FALLBACK_UNAVAILABLE_MESSAGE` is spoken instead of guessing.
- `max_tokens: 400` on every LLM request bounds worst-case generation time. `REPEAT_LIMIT = 3`
  aborts generation early if the same sentence repeats 3 times in a row — a partial backstop only
  (doesn't catch slower cycles or a single repeated token with no terminating punctuation);
  `max_tokens` is the real guarantee.

**laya-service was evaluated as a replacement for `FORCE_TOOL_PATTERNS` and rejected** — deployed
(port 8097, see table above) but intentionally not called from `voice_assistant.py`. The idea: a
real local classifier (laya-ai.com, fast forward-pass routing/intent classification instead of text
generation) should beat a regex list at deciding which tool a query needs. `laya_benchmark.py` (a
manual, one-off CLI, not part of the deployed pipeline — same spirit as
`validate_orientation_model.py`) validated this on-box before any wiring was attempted, and it
failed on both axes it checked:
- **Latency**: avg 1.5s / p95 2.8s per classification on this box's CPU (AMD FX-8120, no AVX2/FMA) —
  laya-ai.com's own docs claim 193-580ms, but that's measured on a 4-core EPYC, a much newer/faster
  CPU. Adding ~1-3s before the LLM call even starts, on every single voice turn, is worse than the
  regex it would replace (near-zero cost).
- **Accuracy**: 9/15 (60%) on a small hand-labeled test set — it correctly handled weather phrasing
  the regex misses (e.g. "will it rain tomorrow"), which was the actual motivation for trying it, but
  missed every `web_search` case outright (e.g. "who is the current US president" classified as
  needing no tool at all), a regression against the existing regex on exactly the query type it's
  most important to catch.

If this gets revisited, re-run `laya_benchmark.py` first — don't assume last time's numbers still
hold. It found the real `/v1/systemone` response shape (undocumented on laya-ai.com):
`resp["answers"]["tool_choice"]["choice"]`, with per-option confidence at
`resp["answers"]["tool_choice"]["probabilities"]`. Worth trying before giving up entirely: tuning the
`criteria` wording sent to it (currently a direct copy of `TOOLS`' LLM-facing descriptions, not
written for a classifier) might fix the accuracy gap, but the latency gap is this box's CPU, not a
tuning problem.

`search_service.py` returns `n=3` results with each snippet truncated to `MAX_SNIPPET_CHARS = 200`,
keeping the synthesis-round prompt small (prompt processing is the dominant latency cost on this
box).

None of the above fixes answer *quality* — the model can still blend stale memorized detail into an
otherwise-correct search result, conflate two different result snippets, or pick the wrong name on
a multi-hop "who currently holds X" question. That's a capability ceiling for this model size, not
a plumbing bug worth patching further here.

## Photo/video library

Classifies a photo/video collection under `/home2/steve` (`photos_root`) by object, scene, and
face, storing results in a shared SQLite database (`photo_library.db`) that a read-only service
queries by category.

### Scanners (manual CLIs, not systemd services)

Both run manually as `steve` on the Fedora box:

```bash
cd /opt/photo-library
python3 photo_scan.py [options]
python3 video_scan.py [options]
```

- `photo_scan.py` — walks `/home2/steve/Pictures` (allowlisted photo extensions, skips GNOME
  screenshot filenames), classifies each new/changed file via image-service `/analyze` and
  scene-service `/classify`, writes to the `photos`/`tags` tables. Before forwarding a photo, checks
  its EXIF Orientation tag: a clean rotation-only tag (1/3/6/8) needs no action (image-service/
  scene-service apply `ImageOps.exif_transpose()` themselves); a missing or mirrored tag (2/4/5/7)
  falls back to orientation-service (see below) and rotates the bytes first if confidence clears a
  threshold. The applied rotation (if any) is recorded in `photos.rotation_degrees`.
- `video_scan.py` — same idempotency model, walks `/home2/steve` (video extensions), writes to
  `videos`/`video_tags`. Extracts `--frames` (default 3) evenly-spaced frames via
  `cv2.VideoCapture` — not ffmpeg, since this box's system `ffmpeg-free` package has H.264/HEVC
  decoding disabled — and merges each frame's tags into one set per video (max confidence per
  label). A subset of old `.avi` files from one camera model fail to open at all and are recorded
  as ordinary error rows, not treated as bugs. Frames never carry EXIF, so orientation-service is
  always consulted (once per video, on the first extracted frame, reused for the rest — a camera's
  physical orientation doesn't change mid-clip); the applied rotation is recorded in
  `videos.rotation_degrees`.

`photo_scan.py` also reads each photo's EXIF GPS and, if present, asks place-service (`/place`) for
the nearest hill and any containing protected area, stored in a separate `places` table
(`place_type` `area`/`hill`) plus `photos.latitude`/`longitude`/`places_checked_at` — a separate
table because `tags.tag_type`'s `CHECK` constraint can't be widened in place in SQLite. A
place-service failure never fails the photo: `places_checked_at` stays NULL and existing places are
kept. `--places-only` does just the place lookup (no ML calls) for `ok` photos with
`places_checked_at IS NULL` — how the existing library gets backfilled; add `--force` to redo every
photo, e.g. after a dataset update. Videos aren't place-tagged (`cv2` doesn't expose container GPS).

Both are idempotent on `(mtime, size)` — an unchanged file already recorded as `ok` is skipped at no
classification cost. Shared flags: `--force` (reclassify everything, e.g. after enrolling a new
face), `--only-unresolved` (reclassify just files with a currently-unrecognized face),
`--retry-errors`, `--limit N`, `--dry-run`, `--workers` (default 4, shared CPU with
llama-server/whisper-server — benchmark before raising).

`photo_scan.py`/`video_scan.py` write to `photo_library.db` as `steve`, while
`photo-library-service` reads it as its own dedicated system user — the one place this project
shares mutable state between a human-run CLI and a systemd service. Reconciled via a
`photo-library` group (`steve` added as a supplementary member) and a setgid, group-writable
service directory, rather than running any service as `steve`.

### Query service

`photo_library_service.py` (port 8095, read-only):

- `GET /photos` / `GET /videos` — filtered by `category`, paginated (`limit`, `offset`), optional
  `random`. Returns `{"path", "filename"}` only, never image bytes.
- `GET /categories` / `GET /video-categories` — label counts per tag type (`scene`/`object`/`face`).
- `GET /photos/faces?path=` — every face tag recorded for one photo, including its bounding box.

`/photos`' `category` also matches a photo's place names (`Exmoor`, `Ben Nevis [Beinn Nibheis]`) or
designations (`national_park`, `national_landscape`, `national_scenic_area`), and `/categories`
includes `area`/`hill` counts — photos only.

`category` accepts a literal scene/object/face label, or two reserved values: `face`/`faces` (any
detected face regardless of recognition) and `unknown_face`/`unknown_faces` (detected but not
recognized — the candidate feed for `face_review.html`).

### Preferences service

`photo_prefs_service.py` (port 8098, read-write) centralizes state that `photo_library_service.py`
deliberately doesn't hold: a slideshow client's live, per-photo rotation override, hidden flag, and
whether `orientation-service` has already been asked about that path. Unlike everything else in this
section, this service is a genuine write path — a client (`photo_slideshow`'s kiosk app) sets these
interactively while browsing, not via a batch scan — so it's a separate service and SQLite DB
(`photo_prefs.db`) rather than new columns on `photos`/`videos`, which already have an unrelated
`rotation_degrees` meaning (a one-time scan-time EXIF correction, not a live user override — see
`PHOTO_PREFS_SERVICE_SPEC.md` at the repo root for the full rationale). Written to and designed by a
peer session working on the separate `photo_slideshow` project (`/home/steve/src/photos`); seeded
once from kiwi's real accumulated local-file data (`seed_data/photo_prefs_seed.json`, gitignored and local only, since it lists real personal photo
paths; removed from git history 2026-12-12) via
`POST /prefs/import` — kiwi's own file remains authoritative until `photo_slideshow` itself migrates
to call this service, a separate follow-up task.

It also holds two user-entered free-text fields per photo, `location` and `description` (a later
addition, not in the original spec): nullable columns, editable via `PATCH` (explicit `null` clears,
blank is stored as `null`, max 2000 chars), and returned as optional `locations`/`descriptions` maps
in `GET /prefs` / `POST /prefs/import`. Added to the already-seeded live DB via an in-place
`ALTER TABLE ... ADD COLUMN` migration on first connection (`_migrate()`), not a schema rebuild.
A third user-editable field, `date`, follows the same pattern but holds a partial-precision ISO 8601
date — `YYYY`, `YYYY-MM` or `YYYY-MM-DD`, whichever the person actually knows, stored as given (no
invented `-01-01`, and it sorts correctly as a plain string). Validated as a real calendar value
(`2014-13`, `2023-02-30`, `May 2014` → 422); `dates` is its bulk map.

### Classification services

- `image_service.py` (port 8092) — YOLOv8n (ONNX Runtime) for object detection, insightface
  (`buffalo_s` pack) for face detection + recognition. Known-face embeddings are `.npz` files under
  `known_faces/`, managed via `/enroll`, `/enrollments`, `/enrollments/{name}`. Applies
  `ImageOps.exif_transpose()` before classification.
- `scene_service.py` (port 8093) — ResNet18 trained on Places365, exported to ONNX. Also applies
  `ImageOps.exif_transpose()` before classification.
- `orientation_service.py` (port 8096) — `swsl_resnext50_32x4d` (ternaus/check_orientation,
  Apache-2.0) trained on OpenImages, exported to ONNX, for 0/90/180/270 rotation detection on
  images/frames that have no usable EXIF of their own. Deliberately does *not* apply
  `exif_transpose` — it exists to judge raw, undecoded pixels. `export_orientation_model.py`
  (run off-box — needs `torch`/`timm`/`check_orientation`, none of which are runtime dependencies)
  produces the ONNX file; `validate_orientation_model.py` (run on-box) checks its accuracy against
  this collection's own EXIF-tagged photos before trusting it in production. Validated 2026-09-16
  against a real 300-photo sample: effectively 299/300 once a false-alarm batch was investigated
  (see below), which set `ORIENTATION_CONFIDENCE_THRESHOLD = 0.9` in both scanners.

  **Known gap, accepted deliberately**: one specific GoPro camera model in this collection writes
  `EXIF Orientation=1` on every photo regardless of true physical orientation — confirmed visually
  on `100GOPRO/*.JPG` files, where the model correctly predicted a 270° correction that EXIF's
  "clean" tag denied was needed. `photo_scan.py`/`video_scan.py` skip the ML call whenever EXIF
  looks unambiguous (values 1/3/6/8), so photos from this camera stay uncorrected — a conscious
  choice (cost of always consulting orientation-service vs. this one camera's quirk) rather than an
  oversight, should it come up again.

Neither the YOLO nor Places365 model has an official pinned ONNX download; both were exported
off-box once and are deployed via `ansible/files/*.onnx` (gitignored), not fetched by the playbook
at run time — same story for the orientation model.

### Dev tools

Served statically by the `playground` service at :8094 (deployed by `backend.yml`):
- `services_playground.html` — tabbed tester UI for every service in this file, including TTS/STT/LLM.
- `face_review.html` — enrollment workflow pulling `unknown_face` candidates and photo bytes (via a
  `./photos` symlink into `photos_root`) straight into the browser.

Not deployed anywhere — open directly in a browser on the same LAN:
- `image_service_test.html`, `image_service_enroll.html`.

`/home2/steve` used to be NFS-exported read-only to host `kiwi` for a slideshow consumer there.
Retired 2026-10-28: `backend.yml`'s NFS section now actively tears it down (removes the
`/etc/exports` line, closes the `nfs` firewalld service, stops/disables `nfs-server`) — don't
re-add the export without checking with the user.

## Place lookups

`place_service.py` (port 8100) answers "where is this?" for a lat/lon from five open datasets, all
requested as WGS84 GeoJSON/CSV so nothing needs reprojecting:

| Source key | Data | Licence |
|---|---|---|
| `hills` | [Database of British and Irish Hills](https://www.hill-bagging.co.uk/dobih) `hillcsv.zip` (v18.6: 21,576 hills incl. Ireland/IoM) | CC BY 4.0 |
| `national_parks` | ONS National Parks (Dec 2022) GB BGC V3 — all 15 GB parks | OGL v3 |
| `national_landscapes_england` | Natural England AONB/National Landscapes feature service, generalised to ~20m server-side | OGL |
| `national_landscapes_wales` | NRW AONBs via DataMapWales WFS (its English half of Wye Valley is dropped; names tidied via `WALES_DISPLAY_NAMES`) | OGL |
| `national_scenic_areas` | Scottish Government NSA OGC feature service (40 NSAs) | OGL |

- **Hill lookup** — nearest hill within `radius_m` (default `PLACE_SERVICE_DEFAULT_RADIUS_M`, 500;
  cap 50 km), optional `classification` filter on DoBIH codes (case-sensitive: `M` ≠ `Ma`). Names are
  returned verbatim, including bracketed alternatives.
- **Area lookup** — shapely `STRtree` point-in-polygon; can return more than one area (an NSA inside a
  national park). Wye Valley is in both the England and Wales layers and is de-duplicated.
- **The service downloads its own area data** into `/opt/place-service/data`. A background thread
  re-checks each area source every `PLACE_SERVICE_REFRESH_SECONDS` (7 days) via
  conditional GET (ETag/Last-Modified) where supported, else a content hash (GeoJSON sources hash only
  `features` — the Scottish feature server embeds a per-request `timeStamp`). New data is
  parsed and validated (required columns / minimum feature counts) before replacing anything; a bad
  download keeps the old data and appears as `last_error` in `/status`. A layer that has never loaded
  returns 503.
- **The hills (DoBIH) layer is updated manually, never by the service** — hill-bagging.co.uk
  refuses scripted downloads (as of 2026-10-30 the server resets the connection for a plain
  `requests` fetch; a browser download works), and the user chose a manual update over working
  around that. To install/update: download `hillcsv.zip` from
  https://www.hill-bagging.co.uk/dobih/downloads/ (new releases roughly twice a year) into
  `ansible/files/hillcsv.zip` (gitignored) and re-run `backend.yml` — a changed file is copied to
  `/opt/place-service/data/hills.zip` and the service restarted. `/status` shows the installed
  version, `auto_refresh: false`, and `fetched_at` as the file's mtime. Without it, `/hill`/`/place`
  return 503.
- A new ONS national parks edition (e.g. Dec 2026) is a different dataset item, not an update to the
  pinned one — bump its URL in `SOURCES` by hand.

## Map tiles

`map_service.py` (port 8099) is a caching reverse proxy in front of [OpenFreeMap](https://openfreemap.org),
giving the LAN a free, open-source, whole-planet vector map tile API with no API key.

- **Deliberately not a proxy for `tile.openstreetmap.org`** — OSM's own
  [tile usage policy](https://operations.osmfoundation.org/policies/tiles/) explicitly forbids
  building a caching/redistributing proxy in front of it. OpenFreeMap is a separate, free,
  open-source project built specifically to be cached and self-hosted (no API key, no rate limit),
  so this service caches locally what would otherwise be a repeated round trip to OpenFreeMap's
  own CDN for every tile.
- **A single generic route** (`GET /{path}`) mirrors OpenFreeMap's own path layout 1:1 — a
  MapLibre GL JS client points `style` at `http://<host>:8099/styles/liberty` exactly as it would
  `https://tiles.openfreemap.org/styles/liberty`. `services_playground.html`'s "Map" tab does
  exactly this (style picker + a live MapLibre GL JS map) as a quick visual test — note it loads
  MapLibre GL JS pinned to `5.9.0`, not the current `6.x` latest, since v6 dropped the classic
  `<script src>`-loadable UMD bundle in favor of ESM-only distribution; 5.x is the newest release
  still usable without a bundler.
- **JSON responses (style documents, TileJSON) are always fetched fresh**, never cached to disk —
  they're small and infrequent relative to tile traffic, and the TileJSON's tile URL template
  includes a timestamp segment that changes whenever OpenFreeMap republishes planet data. Every
  absolute `https://tiles.openfreemap.org/...` URL inside them is rewritten to this service's own
  base URL (derived from the incoming request) before being returned, so a client never gets
  bounced back out to the real OpenFreeMap — everything downstream (tiles, sprites, fonts, the
  `natural_earth` hillshade raster layer) resolves through this same cache.
- **Everything else is cached to disk forever once fetched** — OpenFreeMap serves these with a
  ~10-year `max-age` itself (each path is content-addressed/versioned, so a given path's bytes
  never change), so there's nothing to invalidate.
- **The cache has a size cap** (`MAP_SERVICE_MAX_CACHE_BYTES`, 20GiB default, set via the systemd
  unit's `Environment=`) since it's a cache of the whole planet, on demand, with no natural
  ceiling otherwise. A write occasionally (not on every request) triggers a check that evicts the
  least-recently-fetched tiles first.
- **Deliberately scoped to one hardcoded upstream host** — a caller only controls which *path* on
  `tiles.openfreemap.org` gets fetched, never which *host*, so this isn't a general-purpose open
  proxy / SSRF vector.

## Immich

A third, independent photo/video system on this box — deliberately **not** integrated with the
Photo/video library section above. Deployed via Docker Compose rather than this repo's usual
systemd-unit-per-service pattern, since Immich is a 4-container stack (server, Postgres+pgvector,
Redis/Valkey, machine-learning) that upstream ships/documents as compose.

- **Reads `/home2/steve/Pictures` as a read-only External Library** (added 2026-10-28), alongside
  whatever gets uploaded directly at `http://192.168.1.109:2283`. Mounted `:ro` at `/mnt/pictures`
  inside `immich-server` — that container path is what's entered as the library's import path in
  Immich's admin UI (Administration → External Libraries; a manual step, not done by Ansible). The
  two photo systems still share no database: Immich's index/thumbnails live in its own Postgres and
  `/opt/immich/upload`, independent of `photo_library.db`. Nothing else under `/home2` is mounted.
- **The External Library mount deliberately has no `:z`/`:Z`** (unlike the upload/Postgres
  mounts below) — Docker would recursively relabel the whole real collection on every container
  (re)create. Instead `backend.yml` adds a persistent `semanage fcontext` rule labeling
  `/home2/steve/Pictures(/.*)?` as `container_ro_file_t` and runs `restorecon` on every play
  (catches files `mv`'d in with a stale label). `immich-server` stays SELinux-confined; the
  scanners (as `steve`) and the playground run unconfined, so the relabel doesn't affect them.
- **Machine learning is deliberately disabled** (no face recognition / CLIP smart search) — this
  box has no GPU and is already on record being wary of CPU-heavy ML work here (see laya-service
  above). The `immich-machine-learning` service is present but commented out in
  `ansible/templates/immich-docker-compose.yml.j2`; uncomment it (and the `model-cache` volume) and
  re-run the playbook to turn it on later.
- **No systemd unit** — unlike every other service in this file, Immich's container lifecycle is
  owned entirely by Docker Compose's own `restart: always` policy. Config changes propagate via
  `docker compose --project-directory /opt/immich up -d` re-applying the templated
  `docker-compose.yml`/`.env` (idempotent itself), not an Ansible `restart <service>` handler —
  there's no systemd unit for one to restart.
- **Runs as root inside its containers, unlike every other service here.** The upstream
  `immich-server` and Postgres images both run as root by design (Postgres's entrypoint drops to
  its internal `postgres` user via `gosu` after `chown`ing its own data directory on first init;
  `immich-server` has no documented PUID/PGID mechanism at all). This means files under
  `/opt/immich/upload` end up root-owned on the host — expected, not a misconfiguration. Don't
  chown `/opt/immich/upload` or `/opt/immich/postgres` to the `immich` service user; it will break
  the containers.
- **Bind mounts use the `:Z` SELinux relabel flag** — this box runs SELinux Enforcing, and
  directories Ansible creates (`/opt/immich/upload`, `/opt/immich/postgres`) get the generic
  `usr_t` label, unlike openedai-speech's Docker-managed named volumes which are labeled
  correctly automatically. Without `:Z` on these two bind mounts in the compose template, both
  `immich-server` and Postgres fail on every file access with a bare "Permission denied" despite
  correct Unix ownership/mode — hit this on first deploy.
- **Postgres/Redis are never exposed to the LAN** — only `immich-server`'s port (2283) is published;
  the other two containers have no `ports:` entry in the compose file at all, reachable only via
  the compose project's own internal Docker network.
- **Docker Compose itself had to be installed** — unlike the Docker engine (assumed pre-existing on
  this box, same as `ollama.service`/`open-webui`), the `docker compose` v2 CLI plugin was not
  present and is installed by `backend.yml` as a single pinned static binary into
  `/usr/libexec/docker/cli-plugins/` (where `docker-buildx` already lives), not via a new dnf repo.
- First-time setup (creating the admin account) must be completed once by hand in the web UI at
  `http://192.168.1.109:2283` after the first deploy — Ansible doesn't do this.
