"""Offline tests: a scripted fake model replaces Ollama, and Wikipedia HTTP is monkeypatched."""
import sqlite3
import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

import tools
from agent import MAX_TOOL_ROUNDS, build_graph, new_turn


class FakeLLM:
    """Returns scripted AIMessages in order; records whether each call was tool-bound."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def bind_tools(self, _tools):
        parent = self

        class Bound:
            def invoke(self, msgs):
                parent.calls.append(("bound", msgs))
                return parent.replies.pop(0)
        return Bound()

    def invoke(self, msgs):
        self.calls.append(("unbound", msgs))
        return self.replies.pop(0)


def call(name, query, cid):
    return {"name": name, "args": {"query": query}, "id": cid, "type": "tool_call"}


WIKI_PAGE = {"query": {"pages": [{"index": 1, "title": "Retrieval-augmented generation",
                                  "fullurl": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
                                  "extract": "RAG is a technique..."}]}}


@pytest.fixture
def wiki_ok(monkeypatch):
    monkeypatch.setattr(tools, "_http_get_json", lambda params: WIKI_PAGE)


def saver(path):
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def unresolved_tool_calls(messages):
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    return [c["id"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls if c["id"] not in answered]


# --- tools ---------------------------------------------------------------

def test_local_docs_relevant_and_irrelevant():
    hits = tools.search_local_docs.invoke({"query": "lost in the middle long context"})
    assert hits[0]["title"].startswith("Lost in the Middle") and hits[0]["key"] == "arxiv:2307.03172"
    assert tools.search_local_docs.invoke({"query": "volcano eruption Iceland"}) == []
    assert tools.search_local_docs.invoke({"query": "python programming language"}) == []  # one weak term is not enough
    assert tools.search_local_docs.invoke({"query": "how to evaluate RAG"})[0]["title"].startswith("Ragas")  # evaluate ~ evaluation
    long_query = "long contexts RAG research effectiveness adding more retrieved passages"  # real model query
    assert "arxiv:2307.03172" in [d["key"] for d in tools.search_local_docs.invoke({"query": long_query})]


def test_wikipedia_empty_vs_network_error(monkeypatch):
    monkeypatch.setattr(tools, "_http_get_json", lambda params: {"batchcomplete": True})
    assert tools.search_wikipedia.invoke({"query": "zzzxqv"}) == []

    def down(params):
        raise httpx.ConnectError("no network")
    monkeypatch.setattr(tools, "_http_get_json", down)
    with pytest.raises(tools.ToolError):
        tools.search_wikipedia.invoke({"query": "RAG"})


# --- graph ---------------------------------------------------------------

def test_parallel_calls_error_handling_and_citations(monkeypatch):
    def down(params):
        raise httpx.ConnectError("no network")
    monkeypatch.setattr(tools, "_http_get_json", down)
    llm = FakeLLM([
        AIMessage("", tool_calls=[call("search_wikipedia", "RAG", "a"), call("search_local_docs", "retrieval augmented generation", "b"),
                                  {"name": "made_up_tool", "args": {}, "id": "c", "type": "tool_call"}]),
        AIMessage("RAG combines a retriever with a generator [S1]. It was invented in 1850 [S9].\n</tool_calls>\n\nSource (confirmed retrieved):\n[S9] Fake paper"),
    ])
    out = build_graph(llm).invoke(new_turn("What is RAG?"))

    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert [m.status for m in tool_msgs] == ["error", "success", "error"]  # network failure handled gracefully
    assert tool_msgs[1].artifact["source_ids"] == ["S1", "S2", "S3"] and tool_msgs[0].artifact["source_ids"] == []
    assert all(m.artifact["duration_s"] >= 0 for m in tool_msgs)
    checks = out["messages"][-1].additional_kwargs
    assert checks["cited"] == ["S1"] and checks["invalid"] == ["S9"] and checks["truncated"] is False
    assert "[S1] Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks - Patrick Lewis et al. (2020)" in tool_msgs[1].content
    assert unresolved_tool_calls(out["messages"]) == []
    answer = out["messages"][-1].content
    assert "[S9]" not in answer and "[unverified]" in answer and "did not match" in answer
    assert "[S1] Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks - Patrick Lewis et al. (2020)" in answer
    assert "tool_call" not in answer
    assert "Fake paper" not in answer and answer.count("Sources") == 1  # model-written list replaced by ours


def test_tool_budget_enforced_by_routing(wiki_ok):
    greedy = [AIMessage("", tool_calls=[call("search_wikipedia", "RAG", f"t{i}")]) for i in range(MAX_TOOL_ROUNDS)]
    llm = FakeLLM(greedy + [AIMessage("Final answer [S1].", tool_calls=[call("search_wikipedia", "more", "x")],
                                      response_metadata={"done_reason": "length"})])
    out = build_graph(llm).invoke(new_turn("What is RAG?"))
    assert out["tool_rounds"] == MAX_TOOL_ROUNDS
    assert [kind for kind, _ in llm.calls] == ["bound"] * MAX_TOOL_ROUNDS + ["unbound"]
    assert unresolved_tool_calls(out["messages"]) == []  # stray call after budget was dropped
    assert out["messages"][-1].content.startswith("Final answer [S1].")
    assert "cut off" in out["messages"][-1].content  # truncated answers are flagged


def test_persistence_stable_ids_and_thread_isolation(tmp_path, wiki_ok):
    db = str(tmp_path / "t.db")
    cfg = {"configurable": {"thread_id": "demo"}}
    turn1 = FakeLLM([AIMessage("", tool_calls=[call("search_wikipedia", "RAG", "a")]), AIMessage("RAG [S1].")])
    build_graph(turn1, saver(db)).invoke(new_turn("What is RAG?"), cfg)

    # "Restart": brand-new connection and graph on the same file.
    turn2 = FakeLLM([AIMessage("", tool_calls=[call("search_local_docs", "lost in the middle", "b"),
                                               call("search_wikipedia", "RAG", "c")]),
                     AIMessage("Long contexts hurt [S2]; see also [S1].")])
    graph = build_graph(turn2, saver(db))
    out = graph.invoke(new_turn("And long contexts?"), cfg)

    ids = {s["key"]: s["id"] for s in out["sources"]}
    assert ids == {WIKI_PAGE["query"]["pages"][0]["fullurl"]: "S1", "arxiv:2307.03172": "S2"}  # dedup + stable IDs
    assert out["tool_rounds"] == 1  # budget was reset for the new question
    first_prompt = turn2.calls[0][1]
    assert any(m.content == "What is RAG?" for m in first_prompt)  # memory from before the restart
    assert any(m.content == "RAG [S1]." for m in first_prompt)  # old answer shown without its reference list
    assert graph.get_state({"configurable": {"thread_id": "other"}}).values == {}  # threads are isolated


def test_model_that_skips_tools_still_gets_one_retrieval_round(wiki_ok):
    llm = FakeLLM([AIMessage("From memory [S1]."), AIMessage("RAG retrieves documents [S1]."),
                   AIMessage("Summary: RAG retrieves documents [S1].")])
    graph, cfg = build_graph(llm, InMemorySaver()), {"configurable": {"thread_id": "t"}}
    out = graph.invoke(new_turn("What is RAG?"), cfg)
    auto_calls = [c for m in out["messages"] if isinstance(m, AIMessage) for c in m.tool_calls]
    assert {c["name"] for c in auto_calls} == {"search_wikipedia", "search_local_docs"}
    assert all(c["args"] == {"query": "What is RAG?"} for c in auto_calls)
    assert out["tool_rounds"] == 1 and "From memory" not in out["messages"][-1].content

    # Once the thread has evidence, the model may answer from stored sources without a new search.
    out = graph.invoke(new_turn("Summarize that."), cfg)
    assert out["tool_rounds"] == 0 and out["messages"][-1].content.startswith("Summary: RAG retrieves documents [S1].")
