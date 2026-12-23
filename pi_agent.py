"""Runs the `pi` coding agent (backed by a local Ollama model) and turns its
NDJSON event stream into a small set of events the web UI can render:
thinking / tool_call / tool_result / text / error / done.
"""

import json
import os
import subprocess
from typing import Iterator


def run_agent(
    prompt: str,
    model: str,
    workspace_dir: str,
    rag_context: str | None = None,
    system_prompt: str | None = None,
) -> Iterator[dict]:
    """Run one agent task in `workspace_dir` and yield simplified UI events."""
    os.makedirs(workspace_dir, exist_ok=True)

    env = os.environ.copy()
    env["OLLAMA_API_KEY"] = "noop"

    cmd = ["pi", "-p", prompt, "--provider", "ollama", "--model", model, "--no-session", "--mode", "json"]
    if system_prompt:
        # Appended (not --system-prompt) so the built-in tool-use instructions
        # that make pi able to use its tools at all are kept intact.
        cmd += ["--append-system-prompt", system_prompt]
    if rag_context:
        cmd += [
            "--append-system-prompt",
            "Use the following excerpts from the user's documents to help with this task, "
            "if they're relevant. Ignore them if they aren't.\n\n" + rag_context,
        ]

    proc = subprocess.Popen(
        cmd,
        cwd=workspace_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    got_text_delta = False

    try:
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue

            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            etype = event.get("type")

            if etype == "turn_start":
                got_text_delta = False

            elif etype == "message_update":
                sub = event.get("assistantMessageEvent", {})
                stype = sub.get("type")

                if stype == "thinking_delta":
                    yield {"type": "thinking", "delta": sub.get("delta", "")}

                elif stype == "text_delta":
                    got_text_delta = True
                    yield {"type": "text", "delta": sub.get("delta", "")}

                elif stype == "toolcall_end":
                    tool_call = sub.get("toolCall", {})
                    yield {
                        "type": "tool_call",
                        "name": tool_call.get("name"),
                        "arguments": tool_call.get("arguments"),
                    }

            elif etype == "tool_execution_end":
                result = event.get("result", {}) or {}
                parts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
                yield {
                    "type": "tool_result",
                    "name": event.get("toolName"),
                    "output": "\n".join(parts),
                    "error": bool(event.get("isError")),
                }

            elif etype == "turn_end" and not got_text_delta:
                # Fallback in case this pi version doesn't stream text_delta
                # events: pull the final text straight from the full message.
                message = event.get("message", {}) or {}
                for block in message.get("content", []):
                    if block.get("type") == "text" and block.get("text"):
                        yield {"type": "text", "delta": block["text"]}

            elif etype == "error":
                yield {"type": "error", "message": event.get("message") or "Agent error."}

        proc.wait()
        if proc.returncode not in (0, None):
            yield {"type": "error", "message": f"pi exited with code {proc.returncode}."}
    finally:
        if proc.poll() is None:
            proc.kill()

    yield {"type": "done"}
