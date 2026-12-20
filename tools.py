"""The two research tools the agent can call.

Each tool returns a list of result dicts: {key, title, url, text, ...}.
`key` is a stable identity used to deduplicate sources across turns.
Tools never invent sources: everything comes from the Wikipedia API or docs/*.json.
"""
import html
import json
import os
import re
import time
from pathlib import Path

import httpx
from langchain_core.tools import tool

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_TIMEOUT_S = 10
# Wikimedia returns 403 unless the User-Agent names the client and a contact (URL or email).
USER_AGENT = f"SuDuResearchAgent/0.1 ({os.getenv('WIKIPEDIA_CONTACT', 'https://github.com/')}; educational demo) httpx"
DOCS_DIR = Path(__file__).parent / "docs"
MIN_DOC_SCORE = 2  # below this a local doc is treated as irrelevant
STOPWORDS = set("a an and are as at be by does do for from how in is it of on or the to what which who why with about".split())


class ToolError(Exception):
    """A tool failed (as opposed to finding nothing). The tools node turns it into an error ToolMessage."""


def _http_get_json(params: dict) -> dict:
    # httpx ships its own CA bundle (certifi); python.org's macOS Python has none, so urllib failed SSL checks.
    for attempt in range(2):
        resp = httpx.get(WIKI_API, params=params, headers={"User-Agent": USER_AGENT}, timeout=WIKI_TIMEOUT_S)
        # Wikimedia rate-limits bursts (429) and sometimes answers "Search is currently too busy":
        # both are transient, so retry once politely, then report the error.
        transient = resp.status_code == 429 or "too busy" in resp.text[:500]
        if not transient or attempt:
            break
        retry_after = resp.headers.get("Retry-After", "")
        time.sleep(min(int(retry_after) if retry_after.isdigit() else 2, 10))
    resp.raise_for_status()
    return resp.json()


@tool
def search_wikipedia(query: str) -> list[dict]:
    """Search English Wikipedia for general or encyclopedic facts. Returns up to 5 articles with intro text."""
    params = {
        "action": "query", "format": "json", "formatversion": "2",
        "generator": "search", "gsrsearch": query, "gsrlimit": "5",
        "prop": "extracts|info", "inprop": "url",
        "exintro": "1", "explaintext": "1", "exsentences": "3", "exlimit": "5",
    }
    try:
        data = _http_get_json(params)
    except (httpx.HTTPError, ValueError) as e:  # network/timeout/HTTP status, or a non-JSON body
        reason = f"HTTP {e.response.status_code} {e.response.reason_phrase}" if isinstance(e, httpx.HTTPStatusError) else str(e)
        raise ToolError(f"Wikipedia request failed: {reason[:150]}") from e
    if "error" in data:
        raise ToolError(f"Wikipedia API error: {data['error'].get('info', data['error'])}")
    pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 0))
    return [
        {
            "key": p["fullurl"].split("#")[0],
            "title": p["title"],
            "url": p["fullurl"],
            "text": html.unescape(p.get("extract", "")).strip(),
            "origin": "Wikipedia",
        }
        for p in pages[:5]
        if p.get("fullurl")
    ]


def _terms(text: str) -> set[str]:
    # Crude stemming by truncation: "evaluate", "evaluation", "evaluating" all become "evalua".
    return {w[:6] for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1}


def _load_docs() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(DOCS_DIR.glob("*.json"))]


@tool
def search_local_docs(query: str) -> list[dict]:
    """Search a small curated library of research papers about retrieval-augmented generation (RAG),
    RAG evaluation and long-context use. Returns matching papers with title, authors and abstract."""
    q = _terms(query)
    scored = []
    for d in _load_docs():
        title, body = _terms(d["title"]), _terms(d["text"])
        # Title matches weigh more than body matches; a single body hit is not enough,
        # and two distinct query terms must match (one for a one-word query).
        score = sum(3 * (t in title) + (t in body) for t in q)
        matched = sum(t in title or t in body for t in q)
        if score >= MIN_DOC_SCORE and matched >= min(2, len(q)):
            scored.append((score, d))
    scored.sort(key=lambda x: -x[0])
    return [
        {
            "key": f"arxiv:{d['id']}",
            "title": d["title"],
            "url": d["url"],
            "text": d["text"],
            "origin": "Local docs",
            "authors": d["authors"],
            "year": d["year"],
        }
        for _, d in scored[:3]
    ]


TOOLS = [search_wikipedia, search_local_docs]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}
