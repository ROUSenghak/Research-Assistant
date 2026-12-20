"""Check that local Ollama can run the agent: versions, model presence, generation, tool calling, latency.

    uv run python preflight.py
"""
import json
import os
import subprocess
import time
import urllib.request

from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from agent import DEFAULT_MODEL

MODEL = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)
BASE = "http://localhost:11434"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as r:
        return json.load(r)


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return "sunny"


def main():
    client = subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()
    print("client:", client or "ollama CLI not found")
    try:
        print("server:", get("/api/version")["version"])
    except OSError as e:
        raise SystemExit(f"Ollama server not responding at {BASE}: {e}. Start it with `ollama serve`.")

    names = [m["name"] for m in get("/api/tags")["models"]]
    if not any(n == MODEL or n == MODEL + ":latest" for n in names):
        raise SystemExit(f"Model {MODEL} not installed (have: {names or 'none'}). Run: ollama pull {MODEL}")
    print("model installed:", MODEL)

    llm = ChatOllama(model=MODEL, temperature=0, num_ctx=8192)
    t = time.perf_counter()
    print("generation:", repr(llm.invoke("Reply with exactly: OK").content), f"({time.perf_counter() - t:.1f}s, includes model load)")

    t = time.perf_counter()
    msg = llm.bind_tools([get_weather]).invoke("What is the weather in Phnom Penh?")
    print("tool_calls:", msg.tool_calls, f"({time.perf_counter() - t:.1f}s)")
    print("tool calls in AIMessage.tool_calls:", "YES" if msg.tool_calls and msg.tool_calls[0]["name"] == "get_weather" else "NO")


if __name__ == "__main__":
    main()
