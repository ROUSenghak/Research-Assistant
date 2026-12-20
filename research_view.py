"""Turns saved graph state into what the Streamlit UI shows. No Streamlit here, so it is easy to test.

Everything shown comes from stored messages: tool calls, ToolMessage artifacts (measured durations, source IDs),
finalize's citation checks and Ollama's own timings. Nothing is estimated or invented.
"""
import re
import time
import zlib
from urllib.parse import urlparse

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def _seconds(m) -> float | None:
    ns = m.response_metadata.get("total_duration")  # Ollama reports nanoseconds
    return round(ns / 1e9, 1) if ns else None


def turns(messages: list) -> list[dict]:
    """Group a thread's messages per question: {question, answer, events} with answer None if never finished."""
    out, calls = [], {}
    for m in messages:
        if isinstance(m, HumanMessage):
            out.append({"question": m.content, "answer": None, "events": []})
            continue
        if not out:
            continue
        events = out[-1]["events"]
        if isinstance(m, AIMessage) and m.tool_calls:
            calls.update({c["id"]: c for c in m.tool_calls})
            events.append({"kind": "plan", "seconds": _seconds(m), "tools": [c["name"] for c in m.tool_calls],
                           "auto": (m.tool_calls[0]["id"] or "").startswith("auto-")})
        elif isinstance(m, ToolMessage):
            art = m.artifact or {}
            # Older saved messages have no artifact: read the IDs from the stored tool output instead.
            ids = art.get("source_ids", re.findall(r"^\[(S\d+)\]", m.text, re.M))
            events.append({"kind": "tool", "tool": m.name, "status": m.status, "source_ids": ids,
                           "query": calls.get(m.tool_call_id, {}).get("args", {}).get("query"),
                           "seconds": art.get("duration_s"),
                           "error": m.text.removeprefix("ERROR: ") if m.status == "error" else None})
        elif isinstance(m, AIMessage):
            kw = m.additional_kwargs
            body = kw.get("answer_body", m.text)
            cited = kw.get("cited", list(dict.fromkeys(re.findall(r"\[(S\d+)\]", body))))
            out[-1]["answer"] = {"body": body, "cited": cited, "invalid": kw.get("invalid", []),
                                 "truncated": kw.get("truncated", False), "checked": "cited" in kw}
            events.append({"kind": "answer", "seconds": _seconds(m)})
            if "cited" in kw:  # finalize ran
                events.append({"kind": "check", "cited": cited, "invalid": kw["invalid"], "truncated": kw["truncated"]})
    return out


def event_markdown(e: dict) -> str:
    """One activity line. Durations appear only when they were measured."""
    secs = "" if e.get("seconds") is None else " · < 0.01 s" if e["seconds"] < 0.01 else f" · {e['seconds']} s"
    if e["kind"] == "plan":
        if e["auto"]:
            return f":material/rule: **Model answered without searching**: discarded, searching with the question{secs}"
        return f":material/route: **Model chose** {', '.join(f'`{t}`' for t in e['tools'])}{secs}"
    if e["kind"] == "tool":
        query = f" “{e['query']}”" if e.get("query") else ""
        if e["status"] == "error":
            return f":material/error: `{e['tool']}`{query} **failed**: {e['error']}{secs}"
        found = f"{len(e['source_ids'])} results: {', '.join(e['source_ids'])}" if e["source_ids"] else "no results"
        return f":material/search: `{e['tool']}`{query} → {found}{secs}"
    if e["kind"] == "answer":
        return f":material/edit_note: **Answer written**{secs}"
    notes = [f"{len(e['cited'])} cited, all retrieved" if e["cited"] else "no retrieved source cited"]
    if e["invalid"]:
        notes.append(f"{len(e['invalid'])} unmatched marked [unverified]")
    if e["truncated"]:
        notes.append("cut off at the length limit")
    return f":material/fact_check: **Citations checked**: {'; '.join(notes)}"


def plain(text: str) -> str:
    """Escape Markdown so retrieved text is shown literally (no stray LaTeX from '$', no injected links)."""
    return re.sub(r"([\\`*_{}\[\]()<>#+|$~!])", r"\\\1", text)


def safe_url(url: str) -> str:
    """A URL usable as a Markdown link target: http(s) only, parentheses and spaces encoded
    (Wikipedia titles like Python_(programming_language) otherwise end the link early)."""
    if urlparse(url).scheme not in ("http", "https"):
        return "#"
    return url.replace("(", "%28").replace(")", "%29").replace(" ", "%20")


def link_citations(body: str, by_id: dict) -> str:
    """[S1] becomes a link labelled S1 to the source (title on hover; the stylesheet draws links that have a
    title as citation chips); bare URLs become short domain links without a title."""
    body = re.sub(r"(?<![(<\[])https?://[^\s)>\]]+",
                  lambda m: f"[{urlparse(m[0]).netloc}]({safe_url(m[0])})", body)

    def link(m):
        s = by_id.get(m[1])
        return f"[{m[1]}]({safe_url(s['url'])} \"{s['title'].replace(chr(34), chr(39))}\")" if s else m[0]
    return re.sub(r"\[(S\d+)\]", link, body)


def turn_sources(turn: dict) -> list[str]:
    """Source IDs for one answer: those it cites (possibly found in earlier turns), then the other
    results of its own searches. Each ID once."""
    cited = turn["answer"]["cited"] if turn["answer"] else []
    found = [sid for e in turn["events"] if e["kind"] == "tool" for sid in e["source_ids"]]
    return list(dict.fromkeys(cited + found))


def follow_up(history: list[dict], by_id: dict) -> str | None:
    """A next question about a source the last answer's searches returned but no answer cited yet.

    Papers come first (local search has a relevance threshold), then Wikipedia articles by their rank
    in the search. None when there is no such source or the question was already asked.
    """
    if not history or not history[-1]["answer"]:
        return None
    cited = {sid for t in history if t["answer"] for sid in t["answer"]["cited"]}
    asked = {t["question"] for t in history}
    ranked = [(not by_id[sid].get("authors"), rank, sid)
              for e in history[-1]["events"] if e["kind"] == "tool"
              for rank, sid in enumerate(e["source_ids"]) if sid in by_id and sid not in cited]
    for *_, sid in sorted(ranked):
        s = by_id[sid]
        # Worded as a search request: the model sees only titles of earlier sources, not their text, so a plain
        # "what does X say?" let it answer from Wikipedia or memory instead of searching for X (seen in a live run).
        where = "the paper library" if s.get("authors") else s.get("origin", "the web")
        article = "" if s.get("authors") else "the article "
        question = f"Search {where}: what does {article}“{s['title']}” say about this?"
        if question not in asked:
            return question
    return None


RAG_PAPER_KEY = "arxiv:2005.11401"  # Lewis et al. 2020, the paper that introduced RAG


def shows_rag_diagram(answer: dict | None, by_id: dict) -> bool:
    """The explanatory RAG diagram belongs only to answers that cite the original RAG paper."""
    return bool(answer) and any(by_id.get(sid, {}).get("key") == RAG_PAPER_KEY for sid in answer["cited"])


def export_markdown(thread_id: str, history: list[dict], by_id: dict) -> str:
    """The conversation as a Markdown file: questions, saved answers, notes and the cited sources."""
    def one_line(text):
        return " ".join(text.split())

    out = [f"# {one_line(history[0]['question'])}" if history else "# Folio conversation", "",
           f"Exported from Folio · thread {thread_id}", ""]
    for t in history:
        out += [f"## {one_line(t['question'])}", ""]
        a = t["answer"]
        if a is None:
            out += ["_No answer was saved for this question._", ""]
            continue
        out += [a["body"], ""]
        if a["truncated"]:
            out += ["_Note: the answer was cut off at the length limit._", ""]
        if a["invalid"]:
            out += [f"_Note: {len(a['invalid'])} citation(s) matched no retrieved source and are marked [unverified]._", ""]
        if not a["cited"]:
            out += ["_Note: this answer cites no retrieved source._", ""]
        refs = [f"- [{sid}] {by_id[sid]['title']} · {source_meta(by_id[sid])} · {by_id[sid]['url']}"
                for sid in a["cited"] if sid in by_id]
        if refs:
            out += ["Sources (confirmed retrieved; not proof of every claim):", *refs, ""]
    return "\n".join(out).rstrip() + "\n"


# Decorative source covers: drawn only from the source's key and type, never from its text.
COVER_COLORS = {"paper": [("#ded9ff", "#5b47bd"), ("#cdece4", "#147466"), ("#d7e7ff", "#34578f"), ("#f5ddee", "#91396e")],
                "web": [("#fee4cf", "#bb572d")]}


def cover_svg(s: dict) -> str:
    """A small generated cover (54x72) for a source card. Deterministic per source key."""
    n = zlib.crc32(s["key"].encode())
    paper = bool(s.get("authors"))
    base, line = COVER_COLORS["paper" if paper else "web"][n % len(COVER_COLORS["paper" if paper else "web"])]
    pattern = (n >> 8) % 3 if paper else 2
    shapes = []
    for j in range(21):
        if pattern == 0:
            shapes.append(f'<ellipse cx="27" cy="36" rx="14" ry="34" transform="rotate({j * 4 - 38} 27 36)"/>')
        elif pattern == 1:
            shapes.append(f'<circle cx="{6 + j * 1.7:.1f}" cy="{22 + j * 1.55:.1f}" r="{7 + j * 0.86:.1f}"/>')
        else:
            shapes.append(f'<path d="M-5 {5 + j * 3} Q19 {48 + j} 28 {12 + j * 2} T59 {11 + j * 3}"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 54 72" width="54" height="72">'
            f'<rect width="54" height="72" rx="3" fill="{base}"/><g stroke="{line}" stroke-width=".8" fill="none">'
            f'{"".join(shapes)}</g><path stroke="#302052" opacity=".14" d="M3 0v72"/></svg>')


SAVED_TABLE = "CREATE TABLE IF NOT EXISTS folio_saved_threads (thread_id TEXT PRIMARY KEY, saved_at REAL NOT NULL)"


def saved_threads(conn) -> set[str]:
    """Threads the user saved in the web UI. A table of our own, next to (not inside) LangGraph's tables."""
    conn.execute(SAVED_TABLE)
    return {r[0] for r in conn.execute("SELECT thread_id FROM folio_saved_threads")}


def set_saved(conn, thread_id: str, saved: bool) -> None:
    with conn:  # commits, or rolls back on error
        conn.execute(SAVED_TABLE)
        if saved:
            conn.execute("INSERT OR REPLACE INTO folio_saved_threads VALUES (?, ?)", (thread_id, time.time()))
        else:
            conn.execute("DELETE FROM folio_saved_threads WHERE thread_id = ?", (thread_id,))


def source_meta(s: dict) -> str:
    """'Lewis et al. · 2020 · Academic paper (arXiv)' or 'Wikipedia article · en.wikipedia.org'."""
    domain = urlparse(s["url"]).netloc
    if s.get("authors"):
        who = s["authors"][0].split()[-1] + (" et al." if len(s["authors"]) > 1 else "")
        return f"{who} · {s['year']} · Academic paper ({domain.removesuffix('.org')})"
    return f"{s.get('origin', 'Web')} article · {domain}"


def list_threads(conn, limit: int = 30) -> list[str]:
    """Thread IDs, most recently active first."""
    # shortcut: reads LangGraph's SQLite table directly (checkpoint IDs are time-ordered UUIDs);
    # fine for a local single-user app, switch to the checkpointer API if the schema changes.
    rows = conn.execute("SELECT thread_id FROM checkpoints GROUP BY thread_id "
                        "ORDER BY MAX(checkpoint_id) DESC LIMIT ?", (limit,)).fetchall()
    return [r[0] for r in rows]
