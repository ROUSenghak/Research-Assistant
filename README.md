# Research Assistant Agent (LangGraph + Ollama)

A research assistant that answers questions with cited sources. It runs fully locally: the model is
`qwen3:4b-instruct` served by Ollama, so no prompt is sent to a paid LLM provider and no API key is needed.

- **3 LangGraph nodes**: `agent` (LLM decides), `tools` (runs tool calls), `finalize` (deterministic citation check).
- **Conditional edges**: `agent → tools` when the model asks for tools and the budget (3 rounds per question) remains, otherwise `agent → finalize`.
- **2 tools**: `search_wikipedia` (live Wikipedia API) and `search_local_docs` (keyword search over 4 verified RAG papers in `docs/`).
- **Persistent memory**: SQLite checkpoints per `thread_id`. Restart the program and the conversation and source IDs (S1, S2, ...) are still there.
- **Error handling**: network failures, unknown tools and bad arguments become error `ToolMessage`s the model can react to. If Ollama is down or the model is missing, the CLI shows a message and keeps running.

See [REPORT.md](REPORT.md) for the architecture diagram, design decisions and trade-offs.

![Folio web UI: a cited answer with its sources panel](screenshots/3_completed_answer.png)

## Setup (macOS, tested on an 8 GB MacBook Air)

```bash
# 0. Get the code
git clone https://github.com/ROUSenghak/Research-Assistant.git
cd Research-Assistant

# 1. Tools
brew install uv ollama          # or see https://docs.astral.sh/uv and https://ollama.com
ollama serve                    # skip if the Ollama app is already running

# 2. Model (about 2.5 GB download; needs that much free disk)
ollama pull qwen3:4b-instruct

# 3. Python 3.12 environment and dependencies (from uv.lock)
uv sync

# 4. Check Ollama, the model and tool calling
uv run python preflight.py
```

On Apple Silicon, `ollama ps` must show `100% GPU` while answering. `100% CPU` means an Intel (Rosetta) build of Ollama is serving, which was 5-20x slower in testing; stop it and start the native Ollama app.

Without uv: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`, then run the commands below with `.venv/bin/python`.

To use another Ollama model: `export OLLAMA_MODEL=qwen3:8b` (it must support tool calling).
Wikimedia asks API clients for a contact in the User-Agent: optionally `export WIKIPEDIA_CONTACT=you@example.com`.

## Run

```bash
uv run python cli.py --thread demo      # command line; /sources lists sources, /quit exits
uv run streamlit run app.py             # Folio web UI on http://localhost:8501 (same memory as the CLI)
uv run pytest -q                        # offline tests (fake model, no network)
```

Conversations are stored in `research.db`. Delete it to start fresh. Different `--thread` values never see each other's state.

## Web interface

Folio opens on an empty research page with three example questions. The sidebar lists earlier conversations (the
CLI's threads included), with a search box, a "Saved" section above "Recent", and the model name and whether Ollama
is reachable. A top bar shows the conversation title with **Save** (stored in Folio's own `folio_saved_threads`
table in `research.db`) and **Export** (a Markdown file with answers, notes and cited sources).

Each question has a "N sources · N tool calls" line that opens that answer in the right panel. Answers show `S#`
citation chips (linking to the source), notes for uncited or unverified claims, a copy action, and a row of citation
buttons that open the source and its retrieved passage in the panel. The panel's **Sources** view separates cited from
retrieved-only sources; **Activity** lists model decisions, each search with its query, result IDs and measured
duration, failures, and the citation check. Below the last answer, Folio suggests a follow-up about a source that the
last search found but no answer has cited yet, worded as a search request such as "Search the paper library: what
does “…” say about this?" (a fixed rule, no extra model call; the model only knows earlier sources by title, so it
has to search again to read one). Answers that cite the original RAG
paper (Lewis et al. 2020) also show a small Retrieve → Augment → Generate diagram, labelled as a general explanation.
The open conversation is kept in the URL (`?t=<thread id>`). All of it is read from the saved graph state; timings
come from Ollama and the tools node. On narrow screens the panel stacks below the answers.

## Demo script

Recorded transcripts of these steps (real runs, unedited) are in `demo/`.

```bash
uv run python cli.py --thread demo
```

1. `What is retrieval-augmented generation and what problem does it solve?`: the model calls both tools in one step (`[tool call]` lines).
2. `How can we evaluate such a system?`: "such a system" is resolved from memory; the model searches `evaluation of retrieval-augmented generation`.
3. `/quit`, then rerun `uv run python cli.py --thread demo`: the header shows the stored messages and sources.
4. `Does adding more retrieved passages to the prompt always help? What does research on long contexts say?`: finds *Lost in the Middle*, reuses earlier IDs.
5. `Summarize our conversation so far in three bullet points with citations.`: answers from stored sources across the restart.
6. `uv run python cli.py --thread other` shows 0 messages: threads are isolated.
7. `./demo/record_errors.sh` triggers real failures: Wikipedia unreachable (dead proxy) and a missing model.

Expect 20-60 s per turn on an 8 GB M-series Mac with the native Ollama app (`ollama ps` should say `100% GPU`).

## Files

| File | Purpose |
|---|---|
| `agent.py` | State, the three nodes, routing, graph construction, SQLite checkpointer |
| `tools.py` | `search_wikipedia` and `search_local_docs` |
| `docs/*.json` | Local corpus: title, authors, year, arXiv URL and abstract, copied from the arXiv API |
| `cli.py` | Command-line interface |
| `app.py` | Folio, the Streamlit research workspace: conversations, cited notes, sources and live activity |
| `research_view.py` | Rebuilds questions, answers and the activity log from saved state; export, follow-up rule, covers, saved threads (no Streamlit; tested) |
| `folio.css`, `.streamlit/config.toml` | Visual theme: white page, gray sidebar, serif headings, one purple accent |
| `preflight.py` | Ollama and tool-calling check |
| `tests/test_agent.py` | Tools, error handling, citations, tool budget, persistence, thread isolation |
| `tests/test_view.py` | Activity log, citation links, source labels, conversation list, export, follow-ups, diagram rule, saved threads |

## Limits

- Citation validation proves only that a cited ID was retrieved, not that the source supports the claim. Live runs show the model sometimes stretching a source.
- The 4B model's tool use is sensitive to prompt wording; the graph adds a search reminder and a first-question fallback (see REPORT.md section 3).
- Wikipedia rate-limits shared IPs (HTTP 429). The agent then continues with local docs; set `WIKIPEDIA_CONTACT` to a real contact to be a well-identified client.
- Keyword retrieval misses paraphrases. Local docs work offline.
