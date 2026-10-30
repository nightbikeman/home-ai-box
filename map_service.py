"""
map-service — a caching reverse proxy in front of OpenFreeMap
(https://openfreemap.org), giving the LAN a free, open-source, whole-planet
vector map tile API with no API key and no per-tile network round trip once
a tile's been fetched once.

Deliberately NOT a proxy for tile.openstreetmap.org — OSM's own tile usage
policy (https://operations.osmfoundation.org/policies/tiles/) explicitly
forbids building a caching/redistributing proxy in front of it. OpenFreeMap
is a separate, free, open-source project built specifically to be cached and
self-hosted (no API key, no rate limit, planet-wide coverage) — this service
just does that caching locally instead of relying on OpenFreeMap's own CDN
for every request.

How a MapLibre GL JS client uses this: point `style` at
`http://<this host>:8099/styles/liberty` (or `bright`/`positron`/`dark`/
`fiord` — see https://openfreemap.org/quick_start/ for the current list;
its "3D" demo button is client-side terrain/pitch added on top of the
plain `liberty` style, not a separate server-side style document, so
there's no `/styles/3d` or `/styles/liberty-3d` to proxy) exactly as you
would `https://tiles.openfreemap.org/styles/liberty`.
Everything downstream — the style document, its TileJSON source, vector
tiles, sprites, fonts, and the raster hillshade background layer — is
fetched through this same service and cached to disk, because every
absolute "https://tiles.openfreemap.org/..." URL inside a JSON response
(style documents and TileJSON) is rewritten to point back at this service
before being returned.

Single endpoint, mirroring OpenFreeMap's own path layout 1:1:

    GET /{path}
        JSON responses (style docs, TileJSON) are always fetched fresh from
        OpenFreeMap (they're small, infrequent relative to tile traffic,
        and can change — e.g. the TileJSON's tile URL template includes a
        timestamp segment that rolls over when OpenFreeMap republishes
        planet data) and have every occurrence of OpenFreeMap's own base
        URL rewritten to this service's.

        Everything else (vector tiles, sprite json/png, font glyph .pbf
        ranges, the natural_earth hillshade raster tiles) is cached to disk
        under CACHE_DIR forever once fetched — OpenFreeMap serves these
        with a ~10-year max-age itself (each path is content-addressed/
        versioned, so a given path's bytes never change), so there's
        nothing to invalidate.

        Upstream 404s/errors are passed through as-is, never cached.

Deliberately scoped to exactly one upstream host (hardcoded, not
client-controlled) — this is a cache in front of OpenFreeMap specifically,
not a general-purpose open proxy, so there's no SSRF surface: the only
thing a caller controls is which *path* on tiles.openfreemap.org gets
fetched, never which *host*.

The on-disk cache has no natural ceiling (it's the whole planet, on demand),
so writes occasionally (~0.5% of the time, not every request — an os.walk
over the whole cache on every write would be wasteful) trigger a check
against MAP_SERVICE_MAX_CACHE_BYTES, evicting the least-recently-fetched
files first.

Run with:
    uvicorn map_service:app --host 0.0.0.0 --port 8099
"""

import logging
import os
import random
from pathlib import Path

import requests
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("map-service")

UPSTREAM = "https://tiles.openfreemap.org"
CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MAX_CACHE_BYTES = int(os.environ.get("MAP_SERVICE_MAX_CACHE_BYTES", str(20 * 1024**3)))  # 20 GiB
EVICT_CHECK_PROBABILITY = 0.005
EVICT_TARGET_FRACTION = 0.9  # evict down to 90% of the cap, not right up to it

REQUEST_TIMEOUT = 15

app = FastAPI()
# LAN-trust, no-auth model throughout this project — open CORS so a browser
# page (MapLibre GL JS, services_playground.html, etc.) can call this
# cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
session = requests.Session()


def cache_paths_for(path: str) -> tuple[Path, Path]:
    """Resolve `path` to (content_file, content_type_sidecar) under CACHE_DIR,
    rejecting anything that would escape it (e.g. `../`)."""
    content = (CACHE_DIR / path).resolve()
    if content != CACHE_DIR.resolve() and CACHE_DIR.resolve() not in content.parents:
        raise ValueError(f"path escapes cache directory: {path!r}")
    return content, content.with_name(content.name + ".ctype")


def evict_if_over_cap() -> None:
    # Group by content file (excluding .ctype sidecars) so a content file
    # and its sidecar are always evicted together — otherwise an eviction
    # pass could strand one half of a pair (harmless, since a lookup
    # requires both to be present for a hit, but a needless leak).
    entries = []
    for f in CACHE_DIR.rglob("*"):
        if f.is_file() and not f.name.endswith(".ctype"):
            ctype_f = f.with_name(f.name + ".ctype")
            size = f.stat().st_size + (ctype_f.stat().st_size if ctype_f.is_file() else 0)
            entries.append((f.stat().st_mtime, f, ctype_f, size))

    total = sum(e[3] for e in entries)
    if total <= MAX_CACHE_BYTES:
        return

    target = int(MAX_CACHE_BYTES * EVICT_TARGET_FRACTION)
    entries.sort(key=lambda e: e[0])  # oldest-fetched first
    freed = 0
    for _, content_f, ctype_f, size in entries:
        if total - freed <= target:
            break
        content_f.unlink(missing_ok=True)
        ctype_f.unlink(missing_ok=True)
        freed += size
    logger.info(f"cache eviction: freed {freed} bytes, {total - freed} remaining")


@app.get("/{path:path}")
def proxy(path: str, request: Request):
    try:
        content_file, ctype_file = cache_paths_for(path)
    except ValueError as e:
        return Response(content=str(e), status_code=400, media_type="text/plain")

    if content_file.is_file() and ctype_file.is_file():
        return Response(content=content_file.read_bytes(), media_type=ctype_file.read_text())

    try:
        upstream_resp = session.get(f"{UPSTREAM}/{path}", timeout=REQUEST_TIMEOUT)
    except requests.RequestException as e:
        logger.warning(f"upstream fetch failed for {path!r}: {e}")
        return Response(content=f"upstream fetch failed: {e}", status_code=502, media_type="text/plain")

    content_type = upstream_resp.headers.get("content-type", "application/octet-stream")

    if upstream_resp.status_code != 200:
        return Response(content=upstream_resp.content, status_code=upstream_resp.status_code, media_type=content_type)

    if "json" in content_type:
        # Style documents and TileJSON — small, infrequent, and can change
        # upstream, so always fetched fresh rather than cached to disk.
        # Rewrite every absolute reference back to OpenFreeMap so it
        # resolves through this same cache instead of straight to
        # tiles.openfreemap.org.
        our_base = f"{request.url.scheme}://{request.url.netloc}"
        body = upstream_resp.text.replace(UPSTREAM, our_base)
        return Response(content=body, media_type=content_type)

    # Everything else (vector tiles, sprites, fonts, hillshade raster tiles)
    # is immutable at this exact path — cache it forever.
    content_file.parent.mkdir(parents=True, exist_ok=True)
    content_file.write_bytes(upstream_resp.content)
    ctype_file.write_text(content_type)
    if random.random() < EVICT_CHECK_PROBABILITY:
        evict_if_over_cap()

    return Response(content=upstream_resp.content, media_type=content_type)
