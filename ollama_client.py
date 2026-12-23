"""Helpers for making sure a local Ollama server is up and talking to it."""

import json
import os
import subprocess
import time
from typing import Iterator

import requests

from config import OLLAMA_CONTEXT_LENGTH, OLLAMA_HOST, STARTUP_TIMEOUT

# Keep the model loaded in memory between messages so a reply doesn't pay
# the multi-second reload cost every time the chat has been idle a bit.
KEEP_ALIVE = "30m"


def is_ollama_running(host: str = OLLAMA_HOST) -> bool:
    try:
        response = requests.get(f"{host}/api/tags", timeout=2)
        return response.ok
    except requests.exceptions.RequestException:
        return False


def start_ollama(host: str = OLLAMA_HOST, timeout: int = STARTUP_TIMEOUT) -> None:
    """Launch `ollama serve` in the background and wait until it responds."""
    env = os.environ.copy()
    env["OLLAMA_CONTEXT_LENGTH"] = str(OLLAMA_CONTEXT_LENGTH)
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=env,
    )

    deadline = time.time() + timeout
    while time.time() < deadline:
        if is_ollama_running(host):
            return
        time.sleep(0.5)

    raise RuntimeError(f"Ollama did not start within {timeout} seconds")


def ensure_ollama_running(host: str = OLLAMA_HOST) -> None:
    if not is_ollama_running(host):
        print("Ollama is not running, starting it...")
        start_ollama(host)
        print("Ollama is up.")
    else:
        print("Ollama is already running.")


def send_prompt(model: str, prompt: str, host: str = OLLAMA_HOST) -> str:
    """Send a prompt to a model via the Ollama API and return the full response text."""
    ensure_ollama_running(host)
    response = requests.post(
        f"{host}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["response"]


def send_chat(model: str, messages: list[dict], host: str = OLLAMA_HOST) -> str:
    """Send a full conversation (list of {role, content}) and return the assistant's reply."""
    ensure_ollama_running(host)
    response = requests.post(
        f"{host}/api/chat",
        json={"model": model, "messages": messages, "stream": False, "keep_alive": KEEP_ALIVE},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def stream_chat(
    model: str, messages: list[dict], host: str = OLLAMA_HOST, options: dict | None = None
) -> Iterator[str]:
    """Send a full conversation and yield the assistant's reply as it's generated."""
    ensure_ollama_running(host)
    payload = {"model": model, "messages": messages, "stream": True, "keep_alive": KEEP_ALIVE}
    if options:
        payload["options"] = options

    with requests.post(
        f"{host}/api/chat",
        json=payload,
        stream=True,
        timeout=120,
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            content = chunk.get("message", {}).get("content", "")
            if content:
                yield content
            if chunk.get("done"):
                break


def list_models(host: str = OLLAMA_HOST) -> list[str]:
    """Return the names of models currently pulled in Ollama."""
    ensure_ollama_running(host)
    response = requests.get(f"{host}/api/tags", timeout=10)
    response.raise_for_status()
    return [model["name"] for model in response.json().get("models", [])]


def embed_texts(model: str, texts: list[str], host: str = OLLAMA_HOST) -> list[list[float]]:
    """Embed a batch of texts, returning one vector per input text."""
    ensure_ollama_running(host)
    response = requests.post(
        f"{host}/api/embed",
        json={"model": model, "input": texts},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embeddings"]
