"""
place-service — "where is this?" lookups over open UK/Irish place datasets:
the nearest named hill within a configurable distance, and which protected
landscape(s) (national park, national landscape / AONB, national scenic
area) a point falls inside. Called by photo_scan.py to tag photos from their
EXIF GPS; not wired into the voice assistant's LLM tool-calling (the Pi has
no location of its own to send).

    GET /hill?lat=&lon=&radius_m=&classification=
        -> {"near": true, "name", "distance_m", "height_m", "classification",
            "hill_number", "latitude", "longitude", "radius_m"}
         | {"near": false, "radius_m"}
        Nearest DoBIH hill within radius_m (default
        PLACE_SERVICE_DEFAULT_RADIUS_M, capped at MAX_RADIUS_M).
        classification optionally restricts to hills carrying any of a
        comma-separated list of DoBIH codes — case-sensitive, since "M"
        (Munro) and "Ma" (Marilyn) are different lists. Bracketed alternative
        names (e.g. "Ben Nevis [Beinn Nibheis]") are returned as DoBIH has them.

    GET /area?lat=&lon=
        -> {"areas": [{"name", "designation"}, ...]}
        Every protected area containing the point — [] if none, and more than
        one is possible (a national scenic area can sit inside a national
        park). designation is one of national_park / national_landscape /
        national_scenic_area; Welsh AONBs are reported as national_landscape,
        the same rebrand England's AONBs went through.

    GET /place?lat=&lon=&radius_m=&classification=
        -> {"hill": <as /hill>, "areas": <as /area's list>}
        Both in one round trip — what photo_scan.py calls.

    GET /status
        -> {"datasets": {<source>: {"loaded", "features", "version",
            "fetched_at", "last_checked_at", "last_error"}, ...},
            "attribution": [...]}

Any layer that has never loaded (first start with no network) returns 503
rather than a misleading empty answer.

Data sources — all free, no API key. Every area source is fetched by this
service itself into DATA_DIR; the hills are the one manual exception:
  - hills: The Database of British and Irish Hills (DoBIH),
    https://www.hill-bagging.co.uk/dobih — CC BY 4.0, attribution "The
    Database of British and Irish Hills v<version>" plus a link. Release
    version is read from the CSV's filename inside the zip (DoBIH_v18_6.csv).
    Updated manually, never fetched by this service: hill-bagging.co.uk
    refuses scripted downloads, so hillcsv.zip is downloaded by hand from
    https://www.hill-bagging.co.uk/dobih/downloads/ into
    ansible/files/hillcsv.zip and installed by backend.yml as
    DATA_DIR/hills.zip (restarting this service to load it).
  - national_parks: ONS "National Parks (December 2022) Boundaries GB BGC
    (V3)" — OGL v3. Covers England, Wales and Scotland. A future ONS edition
    (e.g. a December 2026 file) is a new dataset item, not an update to this
    one — bump SOURCES' URL by hand if one appears.
  - national_landscapes_england: Natural England "Areas of Outstanding
    Natural Beauty (England)" — OGL, (c) Natural England. Fetched from its
    ArcGIS feature service generalised to ~20m (maxAllowableOffset), the
    same resolution as the ONS file; full resolution is ~40MB for no
    practical gain here.
  - national_landscapes_wales: Natural Resources Wales AONBs via DataMapWales
    WFS — OGL. Its "WYE VALLEY (England)" feature is dropped since Natural
    England's layer already covers that half.
  - national_scenic_areas: Scottish Government National Scenic Areas OGC
    feature service — OGL.
Every source is requested as WGS84 lon/lat GeoJSON (or CSV with lat/lon
columns), so no reprojection is needed.

Auto-update (area sources only): a background thread re-checks each every
PLACE_SERVICE_REFRESH_SECONDS (default 7 days — DoBIH itself only releases
about twice a year), using a conditional GET where the server supports
ETag/Last-Modified, and a content hash otherwise. New data is parsed and
validated (required columns, a minimum feature count) before it replaces
anything — a bad or truncated download keeps the previous data in service
and is reported as last_error in /status. Swapped in live, no restart.

Run with:
    uvicorn place_service:app --host 0.0.0.0 --port 8100
"""

import bisect
import csv
import hashlib
import io
import json
import logging
import math
import os
import re
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import requests
import shapely
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from shapely.geometry import Point, shape

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("place-service")

DATA_DIR = Path(os.environ.get("PLACE_SERVICE_DATA_DIR", Path(__file__).parent / "data"))
DEFAULT_RADIUS_M = float(os.environ.get("PLACE_SERVICE_DEFAULT_RADIUS_M", "500"))
REFRESH_SECONDS = int(os.environ.get("PLACE_SERVICE_REFRESH_SECONDS", str(7 * 24 * 3600)))
MAX_RADIUS_M = 50_000
# How often the background thread wakes to see whether any source is due —
# independent of REFRESH_SECONDS, so shortening that for testing takes
# effect without waiting out a long sleep.
CHECK_TICK_SECONDS = 60
UNLOADED_RETRY_SECONDS = 3600
FETCH_TIMEOUT = (30, 300)
EARTH_RADIUS_M = 6_371_008.8
METRES_PER_DEGREE_LAT = 111_320

DOBIH_REQUIRED_COLUMNS = {"Number", "Name", "Classification", "Metres", "Latitude", "Longitude"}
DOBIH_VERSION_RE = re.compile(r"DoBIH_v(\d+)_(\d+)\.csv$", re.IGNORECASE)
# 21,576 rows in v18.6 — a "successful" download far short of that is
# truncated or the wrong file, not a real release.
DOBIH_MIN_ROWS = 15_000

# NRW publishes upper-case, space-padded names, with Wye Valley split into
# "(England)"/"(Wales)" halves. Mapped to the names the AONBs themselves now
# use; anything not listed here (a new designation) falls back to .title().
WALES_DISPLAY_NAMES = {
    "LLYN": "Llŷn",
    "YNYS MON/ANGLESEY": "Anglesey",
    "GOWER": "Gower",
    "BRYNIAU CLWYD A DYFFRYN DYFRDWY/CLWYDIAN RANGE AND DEE VALLEY": "Clwydian Range and Dee Valley",
    "WYE VALLEY": "Wye Valley",
}


def _wales_name(raw):
    name = " ".join(raw.split())
    if name.endswith("(England)"):
        return None
    name = name.removesuffix("(Wales)").strip()
    return WALES_DISPLAY_NAMES.get(name, name.title())


def _england_name(raw):
    # Natural England title-cases every word ("Isles Of Scilly").
    return " ".join(raw.split()).replace(" Of ", " of ")


SOURCES = {
    "hills": {
        "kind": "dobih",
        # Manual — see the module docstring. Read from DATA_DIR/hills.zip only.
        "auto_refresh": False,
        "attribution": "The Database of British and Irish Hills {version}, CC BY 4.0 — www.hill-bagging.co.uk/dobih",
    },
    "national_parks": {
        "kind": "geojson",
        "url": "https://open-geography-portalx-ons.hub.arcgis.com/api/download/v1/items/8cfb728e1d6f4f58b0e764de8a4ebc47/geojson?layers=0",
        "name_field": "NPARK22NM",
        "designation": "national_park",
        "min_features": 15,
        "attribution": "Source: Office for National Statistics licensed under the Open Government Licence v3.0. Contains OS data © Crown copyright and database right",
    },
    "national_landscapes_england": {
        "kind": "geojson",
        "url": (
            "https://services.arcgis.com/JJzESW51TqeY9uat/arcgis/rest/services/"
            "Areas_of_Outstanding_Natural_Beauty_England/FeatureServer/0/query"
            "?where=1%3D1&outFields=NAME&outSR=4326&f=geojson&geometryPrecision=5&maxAllowableOffset=0.0002"
        ),
        "name_field": "NAME",
        "name_fn": _england_name,
        "designation": "national_landscape",
        "min_features": 30,
        "attribution": "© Natural England copyright, Open Government Licence. Contains OS data © Crown copyright and database right",
    },
    "national_landscapes_wales": {
        "kind": "geojson",
        "url": (
            "https://datamap.gov.wales/geoserver/ows?service=WFS&version=2.0.0&request=GetFeature"
            "&typeNames=inspire-nrw:NRW_AONB&outputFormat=application/json&srsName=EPSG:4326"
        ),
        "name_field": "AONB_NAME",
        "name_fn": _wales_name,
        "designation": "national_landscape",
        "min_features": 5,
        "attribution": "Contains Natural Resources Wales information © Natural Resources Wales and database right, Open Government Licence",
    },
    "national_scenic_areas": {
        "kind": "geojson",
        "url": (
            "https://maps.data.gov.scot/arcgis/rest/services/NationalScenicAreas/OGCFeatureServer/"
            "collections/0/items?f=application%2fgeo%2bjson&limit=1000"
        ),
        "name_field": "nsaname",
        "designation": "national_scenic_area",
        "min_features": 35,
        "attribution": "© Scottish Government, Open Government Licence. Contains OS data © Crown copyright and database right",
    },
}

AREA_SOURCES = [name for name, src in SOURCES.items() if src["kind"] == "geojson"]

# Live in-memory layers, replaced wholesale on refresh (a single dict-entry
# assignment, so a request never sees a half-built layer). status is
# per-source bookkeeping persisted to <source>.meta.json.
layers = {}
status = {name: {"loaded": False, "features": 0, "version": None, "fetched_at": None,
                 "last_checked_at": None, "last_error": None,
                 "auto_refresh": src.get("auto_refresh", True)} for name, src in SOURCES.items()}
status_lock = threading.Lock()
session = requests.Session()


def _now():
    return datetime.now(timezone.utc).isoformat()


# --- parsing ---------------------------------------------------------------

class HillLayer:
    """DoBIH hills sorted by latitude, so a radius lookup bisects to the
    latitude band first and only computes haversine for that slice."""

    def __init__(self, hills, version):
        hills.sort(key=lambda h: h["latitude"])
        self.hills = hills
        self.lats = [h["latitude"] for h in hills]
        self.version = version

    def __len__(self):
        return len(self.hills)

    def nearest(self, lat, lon, radius_m, codes=None):
        dlat = radius_m / METRES_PER_DEGREE_LAT
        dlon = radius_m / (METRES_PER_DEGREE_LAT * max(math.cos(math.radians(lat)), 0.01))
        best, best_dist = None, None
        lo = bisect.bisect_left(self.lats, lat - dlat)
        hi = bisect.bisect_right(self.lats, lat + dlat)
        for hill in self.hills[lo:hi]:
            if abs(hill["longitude"] - lon) > dlon:
                continue
            if codes and not codes.intersection(hill["classification"]):
                continue
            dist = haversine_m(lat, lon, hill["latitude"], hill["longitude"])
            if dist <= radius_m and (best_dist is None or dist < best_dist):
                best, best_dist = hill, dist
        return best, best_dist


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def parse_dobih(path):
    with zipfile.ZipFile(path) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(f"expected exactly one CSV in the DoBIH zip, found {csv_names}")
        match = DOBIH_VERSION_RE.search(csv_names[0])
        version = f"v{match.group(1)}.{match.group(2)}" if match else None
        text = zf.read(csv_names[0]).decode("utf-8-sig")

    reader = csv.reader(io.StringIO(text))
    # DoBIH's header row has a leading space on every column after the first.
    header = [h.strip() for h in next(reader)]
    missing = DOBIH_REQUIRED_COLUMNS - set(header)
    if missing:
        raise ValueError(f"DoBIH CSV is missing column(s) {sorted(missing)}")

    hills = []
    for values in reader:
        row = dict(zip(header, values))
        try:
            lat, lon = float(row["Latitude"]), float(row["Longitude"])
        except ValueError:
            continue
        hills.append({
            "name": row["Name"].strip(),
            "hill_number": int(row["Number"]),
            "height_m": float(row["Metres"]) if row["Metres"] else None,
            "classification": [c for c in row["Classification"].split(",") if c],
            "latitude": lat,
            "longitude": lon,
        })
    if len(hills) < DOBIH_MIN_ROWS:
        raise ValueError(f"only {len(hills)} hills parsed, expected at least {DOBIH_MIN_ROWS}")
    return HillLayer(hills, version)


class AreaLayer:
    def __init__(self, areas):
        self.areas = areas
        self.tree = shapely.STRtree([geom for geom, _ in areas])

    def __len__(self):
        return len(self.areas)

    def containing(self, point):
        return [self.areas[i][1] for i in self.tree.query(point, predicate="intersects")]


def parse_area_geojson(path, src):
    with open(path, "rb") as f:
        collection = json.load(f)
    name_fn = src.get("name_fn", lambda raw: " ".join(raw.split()))
    areas = []
    for feature in collection.get("features", []):
        if not feature.get("geometry"):
            continue
        name = name_fn(feature["properties"][src["name_field"]] or "")
        if not name:
            continue
        geom = shape(feature["geometry"])
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        areas.append((geom, {"name": name, "designation": src["designation"]}))
    if len(areas) < src["min_features"]:
        raise ValueError(f"only {len(areas)} areas parsed, expected at least {src['min_features']}")
    return AreaLayer(areas)


def parse_source(name, path):
    src = SOURCES[name]
    if src["kind"] == "dobih":
        return parse_dobih(path)
    return parse_area_geojson(path, src)


# --- fetching / refresh ------------------------------------------------------

def _data_path(name):
    return DATA_DIR / (f"{name}.zip" if SOURCES[name]["kind"] == "dobih" else f"{name}.geojson")


def _meta_path(name):
    return DATA_DIR / f"{name}.meta.json"


def _load_meta(name):
    try:
        return json.loads(_meta_path(name).read_text())
    except (FileNotFoundError, ValueError):
        return {}


def _save_meta(name, meta):
    tmp = _meta_path(name).with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, _meta_path(name))


def _install_layer(name, layer, meta):
    layers[name] = layer
    with status_lock:
        status[name].update({
            "loaded": True,
            "features": len(layer),
            "version": getattr(layer, "version", None),
            "fetched_at": meta.get("fetched_at"),
            "last_checked_at": meta.get("last_checked_at"),
        })


def load_from_disk(name):
    path = _data_path(name)
    if not path.exists():
        return
    try:
        layer = parse_source(name, path)
    except Exception as exc:
        logger.error(f"[{name}] on-disk data failed to load: {exc}")
        with status_lock:
            status[name]["last_error"] = f"on-disk data failed to load: {exc}"
        return
    meta = _load_meta(name)
    if not SOURCES[name].get("auto_refresh", True):
        # Installed by hand/Ansible, so the file itself is the only record
        # of when this data arrived.
        meta = {"fetched_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()}
    _install_layer(name, layer, meta)
    logger.info(f"[{name}] loaded {len(layer)} feature(s) from {path}")


def _content_hash(name, path):
    """Hash of what actually matters in a download. GeoJSON sources hash
    only their features — the Scottish Government feature server embeds a
    per-request "timeStamp" in the collection, so raw bytes never match."""
    if SOURCES[name]["kind"] == "dobih":
        return hashlib.sha256(path.read_bytes()).hexdigest()
    with open(path, "rb") as f:
        features = json.load(f).get("features", [])
    return hashlib.sha256(json.dumps(features, sort_keys=True).encode()).hexdigest()


def refresh(name):
    """One update check for one source. Never raises — any failure leaves
    the current layer in service and is recorded as last_error."""
    src = SOURCES[name]
    meta = _load_meta(name)
    have_data = _data_path(name).exists()
    headers = {}
    if have_data and meta.get("etag"):
        headers["If-None-Match"] = meta["etag"]
    if have_data and meta.get("last_modified"):
        headers["If-Modified-Since"] = meta["last_modified"]

    tmp = _data_path(name).with_suffix(".download")
    try:
        with session.get(src["url"], headers=headers, stream=True, timeout=FETCH_TIMEOUT) as resp:
            if resp.status_code == 304:
                logger.info(f"[{name}] not modified")
                meta["last_checked_at"] = _now()
                _save_meta(name, meta)
                with status_lock:
                    status[name].update({"last_checked_at": meta["last_checked_at"], "last_error": None})
                return
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    f.write(chunk)
            new_meta = {
                "etag": resp.headers.get("ETag"),
                "last_modified": resp.headers.get("Last-Modified"),
                "sha256": _content_hash(name, tmp),
                "last_checked_at": _now(),
            }

        if name in layers and new_meta["sha256"] == meta.get("sha256"):
            logger.info(f"[{name}] unchanged (same content hash)")
            tmp.unlink()
            new_meta["fetched_at"] = meta.get("fetched_at")
            _save_meta(name, new_meta)
            with status_lock:
                status[name].update({"last_checked_at": new_meta["last_checked_at"], "last_error": None})
            return

        layer = parse_source(name, tmp)
        os.replace(tmp, _data_path(name))
        new_meta["fetched_at"] = new_meta["last_checked_at"]
        _save_meta(name, new_meta)
        _install_layer(name, layer, new_meta)
        with status_lock:
            status[name]["last_error"] = None
        logger.info(f"[{name}] updated: {len(layer)} feature(s), version={getattr(layer, 'version', None)}")
    except Exception as exc:
        logger.error(f"[{name}] refresh failed, keeping existing data: {exc}")
        tmp.unlink(missing_ok=True)
        # Still record the attempt, so a persistently broken upstream is
        # retried on the normal schedule rather than every tick.
        meta["last_checked_at"] = _now()
        try:
            _save_meta(name, meta)
        except OSError:
            pass
        with status_lock:
            status[name].update({"last_checked_at": meta["last_checked_at"], "last_error": str(exc)})


def _is_due(name):
    checked = _load_meta(name).get("last_checked_at")
    if not checked:
        return True
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(checked)).total_seconds()
    # A source with nothing in service retries sooner than the normal
    # schedule, but not every tick — a persistently broken upstream
    # shouldn't be hammered once a minute.
    if name not in layers:
        return age >= min(UNLOADED_RETRY_SECONDS, REFRESH_SECONDS)
    return age >= REFRESH_SECONDS


def refresh_loop(stop):
    while not stop.is_set():
        for name in SOURCES:
            if stop.is_set():
                return
            if SOURCES[name].get("auto_refresh", True) and _is_due(name):
                refresh(name)
        stop.wait(CHECK_TICK_SECONDS)


@asynccontextmanager
async def lifespan(app):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in SOURCES:
        load_from_disk(name)
    stop = threading.Event()
    thread = threading.Thread(target=refresh_loop, args=(stop,), daemon=True)
    thread.start()
    yield
    stop.set()


# --- API --------------------------------------------------------------------

app = FastAPI(lifespan=lifespan)
# LAN-trust, no-auth model throughout this project — open CORS so a
# browser-based test page (e.g. services_playground.html) can call this
# cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _hill_lookup(lat, lon, radius_m, classification):
    layer = layers.get("hills")
    if layer is None:
        raise HTTPException(503, "hill data not installed — see /status and place_service.py's docstring")
    radius_m = DEFAULT_RADIUS_M if radius_m is None else radius_m
    codes = {c.strip() for c in classification.split(",") if c.strip()} if classification else None
    hill, dist = layer.nearest(lat, lon, radius_m, codes)
    if hill is None:
        return {"near": False, "radius_m": radius_m}
    return {"near": True, **hill, "distance_m": round(dist), "radius_m": radius_m}


def _area_lookup(lat, lon):
    missing = [name for name in AREA_SOURCES if name not in layers]
    if len(missing) == len(AREA_SOURCES):
        raise HTTPException(503, "area data not loaded yet — see /status")
    point = Point(lon, lat)
    found = []
    for name in AREA_SOURCES:
        if name in layers:
            for area in layers[name].containing(point):
                # Wye Valley appears in both the England and Wales layers.
                if area not in found:
                    found.append(area)
    return found


LAT = Query(..., ge=-90, le=90)
LON = Query(..., ge=-180, le=180)
RADIUS = Query(None, gt=0, le=MAX_RADIUS_M)


@app.get("/hill")
def hill(lat: float = LAT, lon: float = LON, radius_m: float | None = RADIUS, classification: str = Query("")):
    result = _hill_lookup(lat, lon, radius_m, classification)
    logger.info(f"/hill {lat},{lon} -> {result.get('name')}")
    return result


@app.get("/area")
def area(lat: float = LAT, lon: float = LON):
    areas = _area_lookup(lat, lon)
    logger.info(f"/area {lat},{lon} -> {[a['name'] for a in areas]}")
    return {"areas": areas}


@app.get("/place")
def place(lat: float = LAT, lon: float = LON, radius_m: float | None = RADIUS, classification: str = Query("")):
    result = {"hill": _hill_lookup(lat, lon, radius_m, classification), "areas": _area_lookup(lat, lon)}
    logger.info(f"/place {lat},{lon} -> {result['hill'].get('name')} {[a['name'] for a in result['areas']]}")
    return result


@app.get("/status")
def get_status():
    with status_lock:
        datasets = {name: dict(s) for name, s in status.items()}
    hills_version = datasets["hills"]["version"] or ""
    attribution = [src["attribution"].format(version=hills_version).replace("  ", " ") for src in SOURCES.values()]
    return {"datasets": datasets, "attribution": attribution}
