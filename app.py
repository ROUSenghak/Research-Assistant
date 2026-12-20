"""Folio: a research workspace over the LangGraph agent (same graph and SQLite memory as the CLI).

    uv run streamlit run app.py

Layout: sidebar (search, saved and recent conversations, model status) | top bar | research notes | sources & activity.
Everything displayed comes from saved graph state or live graph events; see research_view.py.
"""
import os
import re
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

import httpx
import streamlit as st
from langchain_core.messages import HumanMessage
from ollama import ResponseError

from agent import DEFAULT_MODEL, SNIPPET_CHARS, new_turn, open_graph
from research_view import (cover_svg, event_markdown, export_markdown, follow_up, link_citations, list_threads, plain,
                           safe_url, saved_threads, set_saved, shows_rag_diagram, source_meta, turn_sources, turns)

DB_PATH = "research.db"
MODEL = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")  # same variable the Ollama client reads
OLLAMA_URL = OLLAMA_URL if "://" in OLLAMA_URL else f"http://{OLLAMA_URL}"
EXAMPLES = [  # questions only; answers always come from the agent
    "What problem does retrieval-augmented generation solve?",
    "Who invented the transistor, and why did it matter?",
    "How does CRISPR gene editing work?",
]
LOGO = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" width="36" height="36"><path fill="#342676" d="M1 7 15 12 18 33 1 26Z"/>'
        '<path fill="#6250c9" d="M5 3 17 10 18 33 5 23Z"/><path fill="#a89aef" d="M11 1 18 9 18 33 11 20Z"/>'
        '<path fill="#4831ac" d="M18 10 34 4 34 25 18 33Z"/><path fill="#7f6ce4" d="M18 10 29 1 29 21 18 33Z"/></svg>')
# Explanatory figure for answers that cite the original RAG paper. Fixed markup of our own; no stored text goes in.
_ART = [
    '<g transform="rotate(-10 41 36)"><rect x="17" y="12" width="38" height="46" rx="4" fill="#c7baff"/></g>'
    '<rect x="25" y="10" width="39" height="48" rx="4" fill="#eeeafe"/><rect x="32" y="15" width="38" height="47" rx="4" fill="white"/>'
    '<path d="M39 24h23m-23 7h17m-17 7h13m-13 7h10"/><circle cx="66" cy="45" r="13" fill="#dbd6ff" fill-opacity=".92"/>'
    '<path d="m75 55 10 10" stroke-width="5"/><path d="M60 44q0-4 5-5" stroke="white" stroke-width="3"/>',
    '<rect x="22" y="10" width="47" height="54" rx="4" fill="white"/><path d="M30 19h27m-27 6h18m-18 25h27m-27 6h21"/>'
    '<rect x="32" y="31" width="50" height="14" rx="3" fill="#d2c8ff"/><path d="M39 38h17m5 0h12"/>'
    '<path d="M78 8q1 9 9 10-8 1-9 10-1-9-9-10 8-1 9-10Z" fill="#9985ed"/>',
    '<path d="M35 21h42q7 0 7 7v21q0 7-7 7h-3v9L61 56H35q-7 0-7-7V28q0-7 7-7Z" fill="#cec3ff"/>'
    '<path d="M22 11h43q7 0 7 7v22q0 7-7 7H42L27 57V47h-5q-7 0-7-7V18q0-7 7-7Z" fill="white"/>'
    '<path d="M25 22h36m-36 7h28m-28 7h20"/><circle cx="73" cy="44" r="12" fill="#725acf"/>'
    '<path d="m67 44 4 4 8-8" stroke="white" stroke-width="2.6"/>',
]
STEPS = {"Retrieve": ("Find relevant text", "The retriever ranks passages by how closely they match the question."),
         "Augment": ("Add it to the prompt", "The system supplies selected passages alongside the original question."),
         "Generate": ("Write the answer", "The model writes a response using the supplied context. "
                                          "Each claim still needs checking.")}
# Drawn with st.image: st.html strips SVG in this Streamlit version.
DIAGRAM = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-20 -14 380 136" width="760" height="272" fill="none" '
    'stroke="#483896" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round" '
    'font-family="-apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">'
    '<defs><pattern id="dots" width="9" height="9" patternUnits="userSpaceOnUse">'
    '<circle cx="1" cy="1" r=".7" fill="#e3e0f3" stroke="none"/></pattern></defs>'
    '<rect x="-20" y="-14" width="380" height="136" fill="#fafaff" stroke="none"/>'
    '<rect x="-20" y="-14" width="380" height="136" fill="url(#dots)" stroke="none"/>'
    + "".join(f'<g transform="translate({i * 120} 0)">{art}</g>' for i, art in enumerate(_ART))
    + "".join(f'<path d="M{104 + i * 120} 37h12" stroke="#9991c3" stroke-dasharray="3 3"/>'
              f'<path d="m{113 + i * 120} 34 3 3-3 3" stroke="#9991c3"/>' for i in range(2))
    + "".join(f'<text x="{50 + i * 120}" y="90" text-anchor="middle" stroke="none" fill="#21212b" '
              f'font-size="13" font-weight="600">{name}</text>'
              f'<text x="{50 + i * 120}" y="106" text-anchor="middle" stroke="none" fill="#636374" '
              f'font-size="10.5">{STEPS[name][0]}</text>' for i, name in enumerate(STEPS))
    + "</svg>")

st.set_page_config(page_title="Folio · Research", page_icon=":material/auto_stories:", layout="wide")
# Our own stylesheet (not user content); st.html drops style-only HTML in this Streamlit version.
st.markdown(f"<style>{Path(__file__).with_name('folio.css').read_text()}</style>", unsafe_allow_html=True)
graph = st.cache_resource(open_graph)(DB_PATH)


@st.cache_data(ttl=15, show_spinner=False)
def ollama_status(model: str) -> str:
    """Real check against the local Ollama server: ready, missing (model not pulled) or offline."""
    try:
        names = {m["name"] for m in httpx.get(f"{OLLAMA_URL}/api/tags", timeout=2).json()["models"]}
    except (httpx.HTTPError, ValueError, KeyError):
        return "offline"
    return "ready" if {model, f"{model}:latest"} & names else "missing"


def db():
    """A short-lived connection for Folio's own table (saved threads); LangGraph keeps its own connection."""
    return closing(sqlite3.connect(DB_PATH, timeout=5))


def open_thread(thread_id: str):
    st.query_params["t"] = thread_id  # the URL keeps the open conversation across refreshes
    st.session_state["thread-search"] = ""


def toggle_saved(thread_id: str, saved: bool):
    with db() as conn:
        set_saved(conn, thread_id, saved)


def show_in_panel(thread_id: str, view: str, turn: int | None, sid: str | None = None):
    """Point the right panel at one answer (and optionally open one source's passage)."""
    st.session_state.update(panel=view, focus_turn=turn, focus_src=sid)
    if sid:
        st.session_state[f"passage-{thread_id}-{sid}"] = True


def ask(question: str):
    st.session_state["pending"] = question


thread = st.query_params.get("t") or f"r-{uuid.uuid4().hex[:8]}"
config = {"configurable": {"thread_id": thread}}
state = graph.get_state(config).values
sources = state.get("sources", [])
by_id = {s["id"]: s for s in sources}
history = turns(state.get("messages", []))
status = ollama_status(MODEL)
if st.session_state.get("open-thread") != thread:  # a different conversation: the panel starts on its overview
    st.session_state.update({"open-thread": thread, "panel": "Sources", "focus_turn": None, "focus_src": None})
with db() as conn:
    saved = saved_threads(conn)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="brand"):
        st.image(LOGO, width=32)
        st.markdown("Folio", width="content")
    st.caption("Research notes with checked sources")
    st.button("New research", icon=":material/add:", type="primary", width="stretch",
              on_click=open_thread, args=(f"r-{uuid.uuid4().hex[:8]}",))
    term = st.text_input("Search conversations", key="thread-search", placeholder="Search conversations",
                         icon=":material/search:", label_visibility="collapsed", live=True).strip().lower()
    conversations = []
    for tid in list_threads(graph.checkpointer.conn):
        msgs = graph.get_state({"configurable": {"thread_id": tid}}).values.get("messages", [])
        questions = [m.content for m in msgs if isinstance(m, HumanMessage)]
        # threads without a question (e.g. only /sources in the CLI) are not conversations
        if questions and term in " ".join(questions).lower():
            conversations.append((tid, questions[0]))
    for heading, group in (("Saved", [c for c in conversations if c[0] in saved]),
                           ("Recent", [c for c in conversations if c[0] not in saved])):
        if group:
            st.caption(heading)
        for tid, title in group:
            st.button(plain(title), key=f"nav-{'active-' if tid == thread else ''}{tid}", type="tertiary",
                      icon=":material/bookmark:" if tid in saved else ":material/chat_bubble:",
                      width="stretch", help=title, on_click=open_thread, args=(tid,))
    if term and not conversations:
        st.caption("No conversation matches your search.")
    st.space("small")
    with st.expander("Session details", icon=":material/info:"):
        st.caption("Thread ID")
        st.code(thread, language=None)
        st.caption(f"{len(history)} questions · {len(sources)} sources · saved in {DB_PATH}")
    st.divider()
    dot, label = {"ready": (":green[●]", "Connected"), "missing": (":orange[●]", f"Not installed: run `ollama pull {MODEL}`"),
                  "offline": (":red[●]", "Ollama is not running")}[status]
    st.caption(f":material/memory: **{MODEL}**  \n{dot} {label}")


# ---------------------------------------------------------------- research notes
def render_meta(i: int, turn: dict):
    """'3 sources | 2 tool calls · 50.3 s' under a question; each opens that answer in the panel."""
    n_src = len(turn_sources(turn))
    steps = [e for e in turn["events"] if e["kind"] != "check"]
    n_tools = sum(e["kind"] == "tool" for e in steps)
    tools = f"{n_tools} tool call{'s' * (n_tools != 1)}"
    if steps and all(e.get("seconds") is not None for e in steps):  # a total only if every step was timed
        tools += f" · {sum(e['seconds'] for e in steps):.1f} s"
    with st.container(horizontal=True, gap="small", key=f"meta-{i}"):
        st.button(f"{n_src} source{'s' * (n_src != 1)}", key=f"meta-src-{i}", type="tertiary",
                  icon=":material/menu_book:", on_click=show_in_panel, args=(thread, "Sources", i))
        st.button(tools, key=f"meta-act-{i}", type="tertiary", icon=":material/timeline:",
                  on_click=show_in_panel, args=(thread, "Activity", i))


def render_diagram(i: int):
    with st.container(key=f"diagram-fig-{i}"):
        st.image(DIAGRAM, width="stretch", alt="Three stages of retrieval-augmented generation: "
                                                 "retrieve (find relevant text), augment (add it to the prompt), "
                                                 "generate (write the answer)")
    step = st.segmented_control("Diagram step", list(STEPS), key=f"diagram-{thread}-{i}", label_visibility="collapsed")
    st.caption(STEPS[step][1] if step else "General explanation of how RAG works, not taken from the cited sources. "
                                           "Select a step for details.")


def render_answer(i: int, turn: dict):
    with st.container(key=f"question-{i}"):
        st.markdown(plain(turn["question"]))
    render_meta(i, turn)
    answer = turn["answer"]
    if answer is None:
        st.caption(":material/warning: No answer was saved for this question: the model stopped before finishing.")
        return
    with st.container(key=f"answer-{i}"):
        st.markdown(link_citations(answer["body"], by_id))
    if shows_rag_diagram(answer, by_id):
        render_diagram(i)
    notes = []
    if not answer["cited"]:
        notes.append(":material/info: No retrieved source is cited: treat this answer as unsupported.")
    if answer["invalid"]:
        notes.append(f":material/warning: {len(answer['invalid'])} citation(s) matched no retrieved source "
                     "and are marked [unverified].")
    if answer["truncated"]:
        notes.append(":material/content_cut: The answer was cut off at the length limit.")
    failed = sum(e["kind"] == "tool" and e["status"] == "error" for e in turn["events"])
    if failed:
        notes.append(f":material/error: {failed} tool call(s) failed; see Activity.")
    for note in notes:
        st.caption(note)
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        with st.popover("Copy", icon=":material/content_copy:", type="tertiary"):
            st.caption("Use the copy icon on the box.")
            st.code(answer["body"], language="markdown", wrap_lines=True)
        cited = [sid for sid in answer["cited"] if sid in by_id]
        if cited:
            st.caption("Cited:", width="content")
        for sid in cited:
            st.button(sid, key=f"chip-{i}-{sid}", help=by_id[sid]["title"], type="tertiary",
                      on_click=show_in_panel, args=(thread, "Sources", i, sid))


def run_research(question: str):
    """Stream the graph and show each real event as it happens, then reload from the checkpoint."""
    with st.container(key="question-live"):
        st.markdown(plain(question))
    seen, shown = [HumanMessage(question)], 0
    with st.status("Researching…", expanded=True) as progress, st.container(key="events-live"):
        try:
            for update in graph.stream(new_turn(question), config, stream_mode="updates"):
                for node, delta in update.items():
                    for m in delta.get("messages", []):
                        if node == "finalize":
                            seen[-1] = m  # finalize replaces the model's raw answer
                        else:
                            seen.append(m)
                    events = turns(seen)[-1]["events"]
                    for e in events[shown:]:
                        st.markdown(event_markdown(e))
                    shown = len(events)
        except (ConnectionError, ResponseError, httpx.HTTPError) as e:  # Ollama down, model missing, runner crash
            progress.update(label="The model did not answer", state="error", expanded=False)
            failure = e
        else:
            progress.update(label="Research complete", state="complete", expanded=False)
            failure = None
    if failure:
        st.error(f"Ollama did not respond: {failure}\n\nStart the Ollama app, check `ollama ps`, then ask again. "
                 "The question stays in this conversation without an answer.", icon=":material/cloud_off:")
        return
    # Show the new answer in the panel, then redraw everything from the saved state.
    st.session_state.update(panel="Sources", focus_turn=None, focus_src=None)
    st.rerun()


# ---------------------------------------------------------------- sources & activity panel
def render_source(s: dict, focused: bool):
    with st.container(key=f"src-{'focus-' if focused else ''}{s['id']}"):
        with st.container(horizontal=True, gap="small"):
            st.image(cover_svg(s), width=42)
            with st.container(gap=None):
                kind = "Paper" if s.get("authors") else s.get("origin", "Web")
                st.caption(f"**{s['id']}** · {plain(kind)}")
                st.markdown(f"[{plain(s['title'])}]({safe_url(s['url'])})")
                st.caption(source_meta(s))
        with st.expander("Retrieved passage", key=f"passage-{thread}-{s['id']}", on_change="rerun"):
            snippet = s.get("snippet", "")
            st.markdown(plain(snippet) + ("…" if len(snippet) >= SNIPPET_CHARS else ""))
            st.markdown(f"[Open original :material/open_in_new:]({safe_url(s['url'])})")


def render_sources(focus: int | None):
    if focus is None:
        cited = {sid for t in history if t["answer"] for sid in t["answer"]["cited"]}
        groups = (("Cited in answers", [s["id"] for s in sources if s["id"] in cited]),
                  ("Retrieved, not cited", [s["id"] for s in sources if s["id"] not in cited]))
        if not sources:
            st.caption("Sources appear here once the assistant searches.")
    else:
        turn = history[focus]
        cited = turn["answer"]["cited"] if turn["answer"] else []
        ids = turn_sources(turn)
        groups = (("Cited in this answer", [sid for sid in ids if sid in cited]),
                  ("Retrieved for this answer, not cited", [sid for sid in ids if sid not in cited]))
        if not ids:
            st.caption("This answer has no retrieved sources.")
    for heading, group in groups:
        group = [sid for sid in group if sid in by_id]
        if group:
            st.caption(f"{heading} · {len(group)}")
        for sid in group:
            render_source(by_id[sid], sid == st.session_state.get("focus_src"))


def render_activity(focus: int | None):
    if not history:
        st.caption("Tool calls and checks appear here.")
    shown = [(focus, history[focus])] if focus is not None else reversed(list(enumerate(history)))
    for i, t in shown:
        if focus is None:
            st.markdown(f"**{plain(t['question'])}**")
        with st.container(key=f"events-tab-{i}"):
            for e in t["events"]:
                st.markdown(event_markdown(e))
            if not t["events"]:
                st.caption("No tool calls or checks were saved for this question.")
        st.divider()


def render_panel():
    view = st.segmented_control("Panel", ["Sources", "Activity"], key="panel", required=True,
                                label_visibility="collapsed", width="stretch")
    focus = st.session_state.get("focus_turn")
    if focus is not None and focus >= len(history):
        focus = None
    if focus is not None and len(history) > 1:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"Answer {focus + 1} of {len(history)}")
            st.button("Whole conversation", key="panel-all", type="tertiary", icon=":material/unfold_more:",
                      on_click=show_in_panel, args=(thread, view, None))
    (render_sources if view == "Sources" else render_activity)(focus)


# ---------------------------------------------------------------- main area
question = st.session_state.pop("pending", None)
if history or question:  # pinned to the bottom of the page, so outside the replaceable slot below
    if follow_up_text := st.chat_input("Ask a follow-up question"):
        question = follow_up_text
# Separate slots for the empty page and the conversation. When the first question starts, the empty page's slot
# becomes a blank element; otherwise Streamlit keeps the empty page on screen (faded) during the whole research run.
start_slot, conversation_slot = st.empty(), st.empty()
if not history and not question:
    with start_slot.container():
        _, center, _ = st.columns([1, 2.2, 1])
        with center:
            st.space("large")
            st.title("What would you like to research?")
            st.markdown("Folio searches Wikipedia and a curated library of papers on retrieval-augmented generation, "
                        "then writes a short note in which each claim points to a retrieved source.")
            if status != "ready":
                st.warning(label, icon=":material/cloud_off:")
            if first := st.chat_input("Ask a research question", key="first-question"):
                ask(first)
                st.rerun()
            st.caption("Examples")
            for n, example in enumerate(EXAMPLES):
                st.button(example, key=f"example-{n}", type="tertiary", icon=":material/arrow_outward:",
                          on_click=ask, args=(example,))
else:
    with conversation_slot.container():
        title = history[0]["question"] if history else question
        with st.container(horizontal=True, vertical_alignment="center", key="topbar"):
            st.markdown(f"Research › **{plain(title)}**", width="stretch")
            if history:
                is_saved = thread in saved
                st.button("Saved" if is_saved else "Save", key="save", type="tertiary",
                          icon=":material/bookmark_added:" if is_saved else ":material/bookmark_add:",
                          help="Remove from saved conversations" if is_saved else "Keep this conversation under Saved",
                          on_click=toggle_saved, args=(thread, not is_saved))
                st.download_button("Export", export_markdown(thread, history, by_id), key="export",
                                   file_name=f"folio-{re.sub(r'[^A-Za-z0-9_-]', '', thread)[:40] or 'thread'}.md",
                                   mime="text/markdown", icon=":material/download:", on_click="ignore",
                                   help="Download this conversation as Markdown")
        notes, panel = st.columns([0.62, 0.38], gap="large")
        with notes:
            if history and not question:
                st.caption(f":material/history: Saved conversation · {len(history)} question"
                           f"{'s' * (len(history) != 1)} · {len(sources)} sources")
            for i, turn in enumerate(history):
                render_answer(i, turn)
                st.divider()
            if question:
                run_research(question)
            elif suggestion := follow_up(history, by_id):
                st.button(plain(suggestion), key="follow-up", type="tertiary", icon=":material/subdirectory_arrow_right:",
                          help="Suggested from a source the last search found but no answer cited yet",
                          on_click=ask, args=(suggestion,))
        with panel:
            render_panel()
