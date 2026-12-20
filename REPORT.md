# Technical Report: Research Assistant Agent

## 1. Architecture

```mermaid
flowchart TD
    U(["User question + thread_id"]) --> START((START))
    START --> A["agent<br/>ChatOllama qwen3:4b-instruct<br/>tools bound until the budget is used"]
    A -- "tool_calls and tool_rounds < 3" --> T["tools<br/>run every call, catch errors,<br/>assign stable IDs S1, S2..."]
    T -- "ToolMessages + new sources" --> A
    A -- "no tool_calls, or budget used" --> F["finalize<br/>(plain Python)<br/>check [S#] citations, add reference list"]
    F --> END((END))
    T -.-> W[("Wikipedia API")]
    T -.-> D[("docs/*.json<br/>4 RAG papers")]
    CP[("SQLite checkpointer<br/>research.db, keyed by thread_id")] -.- A
```

**State**: `messages` (with the `add_messages` reducer), `sources` (every source retrieved in the thread, with
ID, dedup key and metadata) and `tool_rounds`. Each question is sent as `{"messages": [q], "tool_rounds": 0}`:
the message is appended, the budget resets, and `sources` is untouched, so history and IDs persist.

**Flow**: `agent` answers or emits tool calls (parallel calls count as one round). The conditional edge sends
tool calls to `tools` while fewer than 3 rounds have run, otherwise to `finalize`. Once the budget is gone, the
model is called with **no tools bound**, so it must answer; `tool_choice` is not used because ChatOllama may
ignore it. `finalize` replaces the answer in place (same message ID) with checked citations and a reference
list built from stored metadata.

## 2. Design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Local 4B model, `temperature=0`, `num_ctx=8192` | Free, private, fits an 8 GB laptop | Weak tool use and citation discipline (§4) |
| `tools` node assigns IDs, deduped by URL / `arxiv:<id>` | Stable across turns and restarts; the model cannot invent a source | It can still cite a real ID for an unsupported claim |
| `finalize` is plain Python | Testable, no extra LLM call | Proves a citation was *retrieved*, not that it *supports* the claim |
| Invalid IDs become `[unverified]` plus a warning | Fake IDs never shown; claims never silently lose their marker | Noisy when the model mis-cites |
| Old turns sent as plain Q&A, old evidence as a "known sources" list | Small prompts; follow-ups can cite earlier `[S1]` | Old passages are not re-shown |
| Keyword scoring with crude stemming, no vector DB | Explainable; enough for 4 papers | Misses synonyms; long queries add weak matches |
| `num_predict=800`, `repeat_penalty=1.15` | Stops runaway loops seen with greedy decoding | Long answers are cut off (and flagged) |

**Error handling**: Wikipedia failures (network, 10 s timeout, HTTP errors) become an error ToolMessage, distinct
from "No results found". 429 and "too busy" get one retry (`Retry-After` up to 10 s). Unknown tools and bad
arguments are caught the same way, so every tool call gets exactly one ToolMessage. If Ollama is down or the
model is missing, the CLI/UI explain the fix and keep running. Truncated answers get a "cut off" note. Retrieved
text is labelled untrusted, which reduces prompt-injection risk without removing it.

## 3. Challenge: getting a 4B model to actually use its tools

The offline tests passed, but the first live run failed at the core task. The model answered *"What is RAG?"*
from memory and cited `[S1]`, a source it never retrieved. `finalize` caught the fake ID, but the agent had done
no research. I measured the model's first decision (tool call or not) instead of guessing:

- **Prompt wording is fragile.** Rephrasing one rule, or adding "at most 150 words", turned 3/3 tool calls into
  1/3. The final prompt is the wording that tested best; a code comment records why.
- **Follow-ups fail for a different reason.** After a long answer in history, the model keeps talking instead
  of searching, even with the known-sources list removed. A one-line reminder placed *after* the question, and
  sent only to the model, fixed 3/3 replayed follow-ups. The model then turns "How can we evaluate such a
  system?" into the query `evaluation of retrieval-augmented generation`: memory feeding retrieval.
- **A safety net for the first question.** If a thread has no evidence and the model still skips tools, the
  graph discards its answer and searches with the user's words. Applying this to every turn stored irrelevant
  pages for "Summarize our conversation" (JFK, 2010s music), so it now runs only while the thread has no sources.

**Other bugs found only by running live**: Wikipedia access failed three ways, hidden by the graceful error
handling (missing CA certificates in python.org's macOS Python, a 403 for a User-Agent without contact info, 429
throttling). One answer looped for 4,700 tokens (9 min). The model copied the reference list from earlier
answers and leaked `</tool_calls>` markup. Tool results hid paper authors, so "Who proposed RAG?" was
unanswerable. A relevance threshold rejected *Lost in the Middle* for long queries. Each has a fix and,
where practical, a test.

## 4. Observed results (8 GB MacBook Air, transcripts in `demo/`)

| Measurement | Intel Homebrew Ollama 0.17 (Rosetta, `100% CPU`) | Native Ollama 0.40.24 (`100% GPU`) |
|---|---|---|
| Simple tool call, warm | 14.7–15.6 s (79 s first) | 2.4–2.9 s (4.4 s first) |
| Agent first decision | 49–241 s | 6–10 s |
| Full turn: search + cited answer | 5 min 22 s | 32–53 s (final run: 46, 32, 42, 38 s) |
| Answer from stored sources (summary) | n/a | 16–18 s (earlier runs; in the final run the model searched again) |

Tool selection, memory across a restart, stable IDs, thread isolation and both error paths behaved as intended
in the final recordings. Swap use of 4–7 GB during testing adds variance.

## 5. Web interface (Folio)

`app.py` is a Streamlit workspace over the same graph and SQLite checkpoints as the CLI, styled after a static HTML
prototype. Sidebar: search, Saved and Recent conversations, model status. Main area: a top bar with Save and Export,
the answers, and a Sources / Activity panel that stacks below the answers on narrow screens. Everything shown is
rebuilt from saved state by `research_view.py`, which does not import Streamlit and is unit-tested. The prototype's
sample answers and keyword matching were not ported.

| Decision | Why | Trade-off |
|---|---|---|
| Inline `S#` chips link to the source; chip buttons under each answer open it in the panel | Streamlit cannot put buttons inside Markdown text | Two citation controls; a custom component could merge them |
| Panel switch is a segmented control, not `st.tabs` | Code can select it, so "3 sources · 2 tool calls" opens the right view for one answer | Looks less like tabs |
| Suggested follow-up from a fixed rule: a source the last search found but no answer cited, papers first | No extra model call (a model-written suggestion would add 5–20 s per turn) | Can suggest a loosely related Wikipedia result |
| RAG diagram only when an answer cites Lewis et al. 2020 | Tied to retrieved evidence, not to question keywords | Fixed content, captioned as not taken from the sources |
| Saved threads in Folio's own table `folio_saved_threads` | LangGraph's checkpoint tables stay untouched | One more table if the storage changes |
| Source covers generated from the source key only | Visual distinction without inventing facts about a source | Decorative; all Wikipedia covers look alike |

**Found in live UI checks** (headless Chrome driving the app against Ollama, on a copy of `research.db`):

- **Follow-up wording steers tool choice.** "What does the paper “…” say about this?" made the model search only
  Wikipedia and answer "based on general knowledge" while citing a Wikipedia article. The model knows earlier
  sources only by title (§2), so it must search again to read one. Worded as "Search the paper library: what does
  “…” say about this?", the suggestion made it call `search_local_docs` with the title and cite the paper. This is
  the same fragility as in §3.
- **Stale empty page.** During a conversation's first question, the empty page stayed on screen, faded, for the
  whole run: Streamlit keeps a replaced block's contents until the run ends, even inside `st.empty()`. Separate
  slots for the empty page and the conversation fixed it.
- **`st.html` strips SVG** in this Streamlit version, so the logo and diagram are drawn with `st.image`.

In the final UI runs (native Ollama), the first activity line appeared 4.5–11 s after asking, a full turn took
24–34 s and a follow-up 22–28 s. Save survived a server restart, and with Ollama unreachable the question failed
with a visible error and the app kept running. `tests/test_view.py` covers the export, follow-up and diagram rules,
covers, URL encoding and saved threads; the screenshots in `screenshots/` come from the live runs.

## 6. Limitations and future improvements

- **Citations are checked for existence, not support.** The model sometimes stretches a source. For example,
  it cites *Lost in the Middle*, a paper about the *position* of relevant information, for claims about
  "irrelevant" passages. Next step: claim-level checks (entailment model or RAGAS-style faithfulness).
- **Memory pressure**: once, the Ollama runner was killed mid-request (`demo/04_runner_crash_recovery.txt`).
  The CLI recovered, but the unanswered question stayed in history and the next turn answered both questions.
  Fix: mark or roll back failed turns.
- **Nondeterministic tool choice**: "Who proposed RAG?" was answered correctly (Lewis et al., 2020) when
  Wikipedia failed and the model fell back to local docs. When Wikipedia worked, the model searched only
  Wikipedia and correctly reported insufficient evidence (`demo/03_authors_question.txt`).
- **Wikipedia throttles this shared IP**, so many runs used local docs only. Set `WIKIPEDIA_CONTACT`, add caching.
- **UI gaps from Streamlit**: no keyboard shortcut for search; inline citation chips open the original page rather
  than the panel; a saved conversation opens at its latest answer because the chat container sticks to the bottom.
- **Next**: BM25 or embeddings for a larger corpus; streaming tokens in the UI; a 20–30 question evaluation set
  to compare prompts and models (e.g. `qwen3:8b`) on tool-call rate and citation support.
