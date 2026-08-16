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

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("search-service")

app = FastAPI()


@app.get("/search")
def search(q: str = Query(..., min_length=1), n: int = 5):
    logger.info(f"query: {q!r} (n={n})")
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(q, max_results=n):
            results.append({
                "title": r.get("title", ""),
                "snippet": r.get("body", ""),
                "url": r.get("href", ""),
            })
    logger.info(f"results: {len(results)} found — {[r['title'] for r in results]}")
    return {"query": q, "results": results}
