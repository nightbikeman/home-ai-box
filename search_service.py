"""
Tiny web-search tool for the voice assistant's LLM tool-calling.

Exposes a single endpoint the LLM's `web_search` tool call resolves to:

    GET /search?q=<query>&n=<count>
    -> {"query": "...", "results": [{"title", "snippet", "url"}, ...]}

Uses DuckDuckGo's free HTML search via the `ddgs` package — no API key
required. Runs on the Fedora inference box alongside whisper.cpp/llama.cpp/
TTS as its own systemd service (see ansible/backend.yml).

Run with:
    uvicorn search_service:app --host 0.0.0.0 --port 8090
"""

import logging

from ddgs import DDGS
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("search-service")

app = FastAPI()
# LAN-trust, no-auth model throughout this project — open CORS so a
# browser-based test page (e.g. services_playground.html) can call this
# cross-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ddgs sometimes returns a full paragraph as a "snippet" (seen live: ~1700
# chars from a single result) — with 5 results that easily balloons the
# LLM's synthesis-round prompt into 1000+ tokens, which measured as the
# dominant cost in a tool-using turn (~39s of a ~70s total). The fact
# being asked about is almost always near the start of a snippet anyway,
# so truncating trades a little completeness for a lot of latency.
MAX_SNIPPET_CHARS = 200


def truncate(text, limit=MAX_SNIPPET_CHARS):
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "..."


@app.get("/search")
def search(q: str = Query(..., min_length=1), n: int = 3):
    logger.info(f"query: {q!r} (n={n})")
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(q, max_results=n):
            results.append({
                "title": r.get("title", ""),
                "snippet": truncate(r.get("body", "")),
                "url": r.get("href", ""),
            })
    logger.info(f"results: {len(results)} found — {[r['title'] for r in results]}")
    return {"query": q, "results": results}
