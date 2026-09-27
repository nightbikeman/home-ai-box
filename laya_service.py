"""
laya_service.py -- thin CORS-enabling wrapper around laya-serve (laya-ai.com,
third-party, Apache 2.0), so the browser-based services_playground.html can
call it cross-origin like every other service in this project.

laya-serve (the laya[serve] package's own console-script entry point) ships
no CORS support at all -- confirmed by reading its installed source
(laya/serve.py): no CORSMiddleware, and its OPTIONS preflight returns a bare
405, which is what a browser's fetch() surfaces as an opaque network error.
Every other hand-written service in this repo (see weather_service.py,
search_service.py) adds the same LAN-trust, no-auth open-CORS middleware;
this module does the same on top of laya.serve.create_app(), which builds
the real app -- including honouring every LAYA_* env var (LAYA_DEVICE,
LAYA_PRELOAD, LAYA_THREADS, etc.), read at app-creation time -- without
requiring any change to laya itself.

Run exactly like every other FastAPI service in this repo:
    python3 -m uvicorn laya_service:app --host 0.0.0.0 --port 8097
"""
from fastapi.middleware.cors import CORSMiddleware
from laya.serve import create_app

app = create_app()

# LAN-trust, no-auth model throughout this project — open CORS so a
# browser-based test page (e.g. services_playground.html) can call this
# cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
