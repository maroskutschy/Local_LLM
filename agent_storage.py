"""File-based storage for 'Code' tab agent task sessions, so history survives restarts."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

DATA_FILE = Path(__file__).parent / "data" / "agent_sessions.json"


def _load() -> list[dict]:
    if not DATA_FILE.exists():
        return []
    with DATA_FILE.open("r", encoding="utf-8") as f:
        return json.load(f).get("sessions", [])


def _save(sessions: list[dict]) -> None:
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    with DATA_FILE.open("w", encoding="utf-8") as f:
        json.dump({"sessions": sessions}, f, ensure_ascii=False, indent=2)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_sessions() -> list[dict]:
    """Return id/title/updated_at for every agent session, newest first."""
    sessions = _load()
    sessions.sort(key=lambda s: s["updated_at"], reverse=True)
    return [
        {"id": s["id"], "title": s["title"], "updated_at": s["updated_at"]}
        for s in sessions
    ]


def get_session(session_id: str) -> dict | None:
    for s in _load():
        if s["id"] == session_id:
            return s
    return None


def create_session(model: str, workspace_dir: str, system_prompt: str = "") -> dict:
    session = {
        "id": str(uuid.uuid4()),
        "title": "New task",
        "model": model,
        "workspace_dir": workspace_dir,
        "system_prompt": system_prompt,
        "steps": [],
        "updated_at": _now(),
    }
    sessions = _load()
    sessions.append(session)
    _save(sessions)
    return session


def update_session(
    session_id: str, steps: list[dict], model: str, workspace_dir: str, system_prompt: str = ""
) -> dict | None:
    sessions = _load()
    for s in sessions:
        if s["id"] == session_id:
            s["steps"] = steps
            s["model"] = model
            s["workspace_dir"] = workspace_dir
            s["system_prompt"] = system_prompt
            s["updated_at"] = _now()
            if s["title"] == "New task":
                first_prompt = next((st["text"] for st in steps if st.get("kind") == "prompt"), "")
                if first_prompt:
                    s["title"] = first_prompt[:40] + ("..." if len(first_prompt) > 40 else "")
            _save(sessions)
            return s
    return None


def delete_session(session_id: str) -> None:
    sessions = [s for s in _load() if s["id"] != session_id]
    _save(sessions)
