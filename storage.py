"""File-based storage for chat conversations, so history survives restarts."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

DATA_FILE = Path(__file__).parent / "data" / "conversations.json"


def _load() -> list[dict]:
    if not DATA_FILE.exists():
        return []
    with DATA_FILE.open("r", encoding="utf-8") as f:
        return json.load(f).get("conversations", [])


def _save(conversations: list[dict]) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with DATA_FILE.open("w", encoding="utf-8") as f:
        json.dump({"conversations": conversations}, f, ensure_ascii=False, indent=2)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_conversations() -> list[dict]:
    """Return id/title/updated_at for every conversation, newest first."""
    conversations = _load()
    conversations.sort(key=lambda c: c["updated_at"], reverse=True)
    return [
        {"id": c["id"], "title": c["title"], "updated_at": c["updated_at"]}
        for c in conversations
    ]


def get_conversation(conversation_id: str) -> dict | None:
    for c in _load():
        if c["id"] == conversation_id:
            return c
    return None


def create_conversation(
    model: str, system_prompt: str = "", temperature: float | None = None, seed: int | None = None
) -> dict:
    conversation = {
        "id": str(uuid.uuid4()),
        "title": "New conversation",
        "model": model,
        "system_prompt": system_prompt,
        "temperature": temperature,
        "seed": seed,
        "messages": [],
        "updated_at": _now(),
    }
    conversations = _load()
    conversations.append(conversation)
    _save(conversations)
    return conversation


def update_conversation(
    conversation_id: str,
    messages: list[dict],
    model: str,
    system_prompt: str = "",
    temperature: float | None = None,
    seed: int | None = None,
) -> dict | None:
    conversations = _load()
    for c in conversations:
        if c["id"] == conversation_id:
            c["messages"] = messages
            c["model"] = model
            c["system_prompt"] = system_prompt
            c["temperature"] = temperature
            c["seed"] = seed
            c["updated_at"] = _now()
            if c["title"] == "New conversation":
                first_user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
                if first_user_msg:
                    c["title"] = first_user_msg[:40] + ("..." if len(first_user_msg) > 40 else "")
            _save(conversations)
            return c
    return None


def delete_conversation(conversation_id: str) -> None:
    conversations = [c for c in _load() if c["id"] != conversation_id]
    _save(conversations)
