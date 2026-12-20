#!/bin/zsh
# Records thread isolation and real error paths (no code changes, only environment):
#   1. another thread sees none of the demo thread's state
#   2. Wikipedia unreachable: HTTPS is sent to a dead proxy; Ollama stays reachable via NO_PROXY
#   3. a model that is not installed
cd "${0:A:h}/.."
run() { echo "\$ $1"; eval "$1"; echo; }
run "printf '/sources\n/quit\n' | uv run python cli.py --thread other"
run "printf 'Who invented the transistor?\n/quit\n' | HTTPS_PROXY=http://127.0.0.1:9 NO_PROXY=localhost,127.0.0.1 uv run python cli.py --thread errors"
run "printf 'What is RAG?\n/quit\n' | OLLAMA_MODEL=no-such-model uv run python cli.py --thread errors-model"
