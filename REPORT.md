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

Live runs also exposed bugs the offline tests could not: silent Wikipedia failures (missing CA certificates, 403,
429), a 4,700-token answer loop and leaked `</tool_calls>` markup. Each has a fix and, where practical, a test.

## 4. Observed results (8 GB MacBook Air, transcripts in `demo/`)

With native Ollama on the GPU, a full turn (search + cited answer) took 32–53 s; an Intel build under Rosetta took
5 min 22 s. Tool selection, memory across a restart, stable IDs, thread isolation and both error paths behaved as
intended in the final recordings.

## 5. Web interface (Folio)

`app.py` is a Streamlit UI over the same graph and SQLite checkpoints as the CLI; everything it shows (answers,
citation chips, sources, a per-answer activity log) is rebuilt from saved state by `research_view.py`, which is
unit-tested without Streamlit. Live UI testing repeated the lesson of §3: a suggested follow-up worded "What does
the paper … say?" made the model search only Wikipedia, while "Search the paper library: …" made it call
`search_local_docs` and cite the paper. Features are described in the README.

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
- **Next**: BM25 or embeddings for a larger corpus; streaming tokens in the UI; a 20–30 question evaluation set
  to compare prompts and models (e.g. `qwen3:8b`) on tool-call rate and citation support.
