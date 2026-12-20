"""The UI helpers must report only what is stored: real IDs, real timings, and nothing for missing data."""
import sqlite3

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from research_view import (cover_svg, event_markdown, export_markdown, follow_up, link_citations, list_threads, plain,
                           safe_url, saved_threads, set_saved, shows_rag_diagram, source_meta, turn_sources, turns)

WIKI = {"id": "S1", "key": "https://en.wikipedia.org/wiki/RAG", "title": "Retrieval-augmented generation", "url": "https://en.wikipedia.org/wiki/RAG",
        "origin": "Wikipedia", "snippet": "RAG is..."}
PAPER = {"id": "S2", "key": "arxiv:2307.03172", "title": "Lost in the Middle", "url": "https://arxiv.org/abs/2307.03172",
         "origin": "Local docs", "authors": ["Nelson F. Liu", "Kevin Lin"], "year": 2023, "snippet": "..."}


def test_turns_rebuilds_activity_from_stored_messages():
    msgs = [
        HumanMessage("What is RAG?"),
        AIMessage("", tool_calls=[{"name": "search_wikipedia", "args": {"query": "RAG"}, "id": "a", "type": "tool_call"},
                                  {"name": "search_local_docs", "args": {"query": "RAG"}, "id": "b", "type": "tool_call"}],
                  response_metadata={"total_duration": 4_100_000_000}),
        ToolMessage("ERROR: HTTP 429 Too Many Requests", tool_call_id="a", name="search_wikipedia", status="error",
                    artifact={"duration_s": 2.0, "source_ids": []}),
        ToolMessage("Retrieved data...\n\n[S2] Lost in the Middle", tool_call_id="b", name="search_local_docs"),  # no artifact
        AIMessage("formatted", additional_kwargs={"answer_body": "Long contexts hurt [S2] [unverified].",
                                                  "cited": ["S2"], "invalid": ["S9"], "truncated": False}),
        HumanMessage("Unfinished question"),
    ]
    first, second = turns(msgs)
    kinds = [e["kind"] for e in first["events"]]
    assert kinds == ["plan", "tool", "tool", "answer", "check"]
    plan, failed, ok = first["events"][:3]
    assert plan["seconds"] == 4.1 and not plan["auto"]
    assert failed["error"] == "HTTP 429 Too Many Requests" and failed["query"] == "RAG"
    assert ok["source_ids"] == ["S2"] and ok["seconds"] is None  # read from content; no timing invented
    assert first["answer"]["cited"] == ["S2"] and first["answer"]["invalid"] == ["S9"]
    assert second == {"question": "Unfinished question", "answer": None, "events": []}

    lines = [event_markdown(e) for e in first["events"]]
    assert "failed" in lines[1] and "2.0 s" in lines[1]
    assert "1 results: S2" in lines[2] and " s" not in lines[2].split("S2")[-1]  # no duration shown
    assert "1 unmatched marked [unverified]" in lines[4]


def test_links_citations_and_shortens_urls():
    out = link_citations("RAG works [S1]. See https://example.org/very/long/path and [S7].", {"S1": WIKI})
    assert '[S1](https://en.wikipedia.org/wiki/RAG "Retrieval-augmented generation")' in out  # chip: has a title
    assert "[example.org](https://example.org/very/long/path)" in out
    assert "[S7]" in out  # unknown IDs are left as they are, never linked to something else


def test_source_meta_and_plain_text():
    assert source_meta(PAPER) == "Liu et al. · 2023 · Academic paper (arxiv)"
    assert source_meta(WIKI) == "Wikipedia article · en.wikipedia.org"
    assert plain("costs $5 [link](x)") == "costs \\$5 \\[link\\]\\(x\\)"


def test_list_threads_most_recent_first(tmp_path):
    from tests.test_agent import FakeLLM
    from agent import build_graph, new_turn

    conn = sqlite3.connect(tmp_path / "t.db", check_same_thread=False)
    graph = build_graph(FakeLLM([AIMessage("A [S1]."), AIMessage("B.")]), SqliteSaver(conn))
    graph.update_state({"configurable": {"thread_id": "old"}}, {"sources": [WIKI]})  # has evidence: no fallback
    graph.invoke(new_turn("first"), {"configurable": {"thread_id": "old"}})
    graph.update_state({"configurable": {"thread_id": "new"}}, {"sources": [WIKI]})
    graph.invoke(new_turn("second"), {"configurable": {"thread_id": "new"}})
    assert list_threads(conn) == ["new", "old"]


RAG = {"id": "S3", "key": "arxiv:2005.11401", "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
       "url": "https://arxiv.org/abs/2005.11401", "origin": "Local docs", "authors": ["Patrick Lewis", "Ethan Perez"],
       "year": 2020, "snippet": "..."}
BY_ID = {s["id"]: s for s in (WIKI, PAPER, RAG)}


def turn(question, cited, found, answered=True):
    events = [{"kind": "tool", "tool": "search_local_docs", "status": "success", "source_ids": found,
               "query": question, "seconds": 0.1, "error": None}]
    answer = {"body": "Body " + " ".join(f"[{c}]" for c in cited), "cited": cited, "invalid": [], "truncated": False,
              "checked": True} if answered else None
    return {"question": question, "answer": answer, "events": events}


def test_turn_sources_cited_first_then_retrieved_once():
    assert turn_sources(turn("q", ["S1"], ["S2", "S1", "S3"])) == ["S1", "S2", "S3"]
    assert turn_sources(turn("q", [], [], answered=False)) == []


def test_follow_up_prefers_uncited_papers_and_never_repeats():
    history = [turn("What is RAG?", ["S2"], ["S1", "S2", "S3"])]
    q = follow_up(history, BY_ID)
    assert q == "Search the paper library: what does “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks” say about this?"
    history.append(turn(q, ["S3"], ["S3"]))
    assert follow_up(history, BY_ID) is None  # only the last answer's searches count, and they found only cited S3
    assert follow_up([turn("q", ["S1"], ["S1"])], BY_ID) is None  # nothing uncited
    assert follow_up([turn("q", [], ["S1"], answered=False)], BY_ID) is None  # unanswered: no suggestion
    wiki_only = follow_up([turn("q", [], ["S1"])], BY_ID)
    assert wiki_only == "Search Wikipedia: what does the article “Retrieval-augmented generation” say about this?"


def test_rag_diagram_only_when_the_rag_paper_is_cited():
    assert shows_rag_diagram(turn("q", ["S3"], ["S3"])["answer"], BY_ID)
    assert not shows_rag_diagram(turn("q", ["S1"], ["S1", "S3"])["answer"], BY_ID)  # retrieved is not enough
    assert not shows_rag_diagram(None, BY_ID)


def test_export_markdown_has_answers_sources_and_gaps():
    history = [turn("What is\nRAG?", ["S1"], ["S1"]), turn("Unfinished", [], [], answered=False)]
    md = export_markdown("demo", history, BY_ID)
    assert md.startswith("# What is RAG?\n\nExported from Folio · thread demo")
    assert "Body [S1]" in md
    assert "- [S1] Retrieval-augmented generation · Wikipedia article · en.wikipedia.org · https://en.wikipedia.org/wiki/RAG" in md
    assert "## Unfinished\n\n_No answer was saved for this question._" in md


def test_cover_is_deterministic_and_contains_no_source_text():
    evil = PAPER | {"title": "<script>alert(1)</script>", "snippet": "<img onerror=x>"}
    svg = cover_svg(evil)
    assert svg == cover_svg(PAPER) and svg.startswith("<svg") and "script" not in svg and "onerror" not in svg
    assert 'fill="#fee4cf"' in cover_svg(WIKI)  # web sources use the orange cover


def test_safe_url_encodes_parentheses_and_refuses_other_schemes():
    assert safe_url("https://en.wikipedia.org/wiki/Python_(programming_language)") == \
        "https://en.wikipedia.org/wiki/Python_%28programming_language%29"
    assert safe_url("javascript:alert(1)") == "#"


def test_saved_threads_round_trip(tmp_path):
    conn = sqlite3.connect(tmp_path / "s.db")
    assert saved_threads(conn) == set()
    set_saved(conn, "demo", True)
    set_saved(conn, "other", True)
    set_saved(conn, "other", False)
    assert saved_threads(sqlite3.connect(tmp_path / "s.db")) == {"demo"}  # committed, visible to a new connection
