import json
import zipfile
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from config import AGENT_MODEL, AGENT_WORKSPACE_DIR, MODEL_NAME
from ollama_client import list_models, stream_chat
import agent_storage
import mlx_debug
import pi_agent
import rag
import storage

RAG_SCORE_THRESHOLD = 0.6
AGENT_WORKSPACE_PATH = Path(__file__).parent / AGENT_WORKSPACE_DIR
PROJECT_ROOT = Path(__file__).parent

# Folders deliberately left out of backups - either huge and re-creatable
# (venv, the downloaded MLX model) or not really "the project" (editor/tool
# config, caches, the agent's sandboxed scratch workspace).
BACKUP_EXCLUDE_DIRS = {"venv", "models_mlx", "__pycache__", ".vscode", ".claude", "agent_workspace", ".git"}
BACKUP_EXCLUDE_SUFFIXES = (".pyc",)

app = Flask(__name__)


@app.route("/")
def index():
    return render_template(
        "index.html",
        default_model=MODEL_NAME,
        default_agent_workspace=str(AGENT_WORKSPACE_PATH),
    )


@app.route("/api/models")
def api_models():
    try:
        return jsonify({"models": list_models()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    messages = data.get("messages") or []
    model = (data.get("model") or MODEL_NAME).strip()
    use_rag = data.get("useRag", True)
    allowed_documents = data.get("documents")
    system_prompt = (data.get("systemPrompt") or "").strip()
    temperature = data.get("temperature")
    seed = data.get("seed")

    if not messages:
        return jsonify({"error": "Conversation is empty."}), 400

    options = {}
    if temperature is not None:
        options["temperature"] = temperature
    if seed is not None:
        options["seed"] = seed

    messages_for_model = messages
    sources = []

    if system_prompt:
        messages_for_model = [{"role": "system", "content": system_prompt}] + messages_for_model

    if use_rag and messages[-1]["role"] == "user":
        try:
            matches = [m for m in rag.search(messages[-1]["content"]) if m["score"] >= RAG_SCORE_THRESHOLD]
            if allowed_documents is not None:
                matches = [m for m in matches if m["source"] in allowed_documents]
        except Exception:
            matches = []

        if matches:
            sources = sorted({m["source"] for m in matches})
            context = "\n\n".join(f"[{m['source']}]\n{m['text']}" for m in matches)
            rag_system_message = {
                "role": "system",
                "content": (
                    "Use the following excerpts from the user's documents to help answer, "
                    "if they're relevant. Ignore them if they aren't.\n\n" + context
                ),
            }
            messages_for_model = messages_for_model[:-1] + [rag_system_message, messages_for_model[-1]]

    def generate():
        try:
            for piece in stream_chat(model, messages_for_model, options=options):
                yield json.dumps({"content": piece}) + "\n"
            if sources:
                yield json.dumps({"sources": sources}) + "\n"
        except Exception as exc:
            yield json.dumps({"error": str(exc)}) + "\n"

    return Response(stream_with_context(generate()), mimetype="application/x-ndjson")


@app.route("/api/agent", methods=["POST"])
def api_agent():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    model = (data.get("model") or AGENT_MODEL).strip()
    workspace_dir = (data.get("workspace_dir") or "").strip() or str(AGENT_WORKSPACE_PATH)
    use_rag = data.get("useRag", True)
    allowed_documents = data.get("documents")
    system_prompt = (data.get("systemPrompt") or "").strip()
    workspace_path = Path(workspace_dir).expanduser()

    if not prompt:
        return jsonify({"error": "Prompt is empty."}), 400

    try:
        workspace_path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return jsonify({"error": f"Can't use folder '{workspace_path}': {exc}"}), 400

    if not workspace_path.is_dir():
        return jsonify({"error": f"'{workspace_path}' is not a folder."}), 400

    rag_context = None
    sources = []

    if use_rag:
        try:
            matches = [m for m in rag.search(prompt) if m["score"] >= RAG_SCORE_THRESHOLD]
            if allowed_documents is not None:
                matches = [m for m in matches if m["source"] in allowed_documents]
        except Exception:
            matches = []

        if matches:
            sources = sorted({m["source"] for m in matches})
            rag_context = "\n\n".join(f"[{m['source']}]\n{m['text']}" for m in matches)

    def generate():
        try:
            for event in pi_agent.run_agent(
                prompt, model, str(workspace_path), rag_context=rag_context, system_prompt=system_prompt
            ):
                yield json.dumps(event) + "\n"
            if sources:
                yield json.dumps({"type": "sources", "sources": sources}) + "\n"
        except Exception as exc:
            yield json.dumps({"type": "error", "message": str(exc)}) + "\n"

    return Response(stream_with_context(generate()), mimetype="application/x-ndjson")


@app.route("/api/agent-sessions", methods=["GET"])
def api_list_agent_sessions():
    return jsonify({"sessions": agent_storage.list_sessions()})


@app.route("/api/agent-sessions", methods=["POST"])
def api_create_agent_session():
    data = request.get_json(silent=True) or {}
    model = (data.get("model") or AGENT_MODEL).strip()
    workspace_dir = (data.get("workspace_dir") or "").strip() or str(AGENT_WORKSPACE_PATH)
    system_prompt = (data.get("system_prompt") or "").strip()
    session = agent_storage.create_session(model, workspace_dir, system_prompt)
    return jsonify(session)


@app.route("/api/agent-sessions/<session_id>", methods=["GET"])
def api_get_agent_session(session_id):
    session = agent_storage.get_session(session_id)
    if session is None:
        return jsonify({"error": "Session not found."}), 404
    return jsonify(session)


@app.route("/api/agent-sessions/<session_id>", methods=["PUT"])
def api_update_agent_session(session_id):
    data = request.get_json(silent=True) or {}
    steps = data.get("steps") or []
    model = (data.get("model") or AGENT_MODEL).strip()
    workspace_dir = (data.get("workspace_dir") or "").strip() or str(AGENT_WORKSPACE_PATH)
    system_prompt = (data.get("system_prompt") or "").strip()

    session = agent_storage.update_session(session_id, steps, model, workspace_dir, system_prompt)
    if session is None:
        return jsonify({"error": "Session not found."}), 404
    return jsonify(session)


@app.route("/api/agent-sessions/<session_id>", methods=["DELETE"])
def api_delete_agent_session(session_id):
    agent_storage.delete_session(session_id)
    return jsonify({"ok": True})


@app.route("/api/documents", methods=["GET"])
def api_list_documents():
    return jsonify({"documents": rag.list_documents()})


@app.route("/api/documents/reindex", methods=["POST"])
def api_reindex_documents():
    try:
        summary = rag.build_index()
        return jsonify(summary)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/backup", methods=["POST"])
def api_backup():
    downloads_dir = Path.home() / "Downloads"
    try:
        downloads_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return jsonify({"error": f"Can't access Downloads folder: {exc}"}), 500

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    backup_name = f"local_llm_backup_{timestamp}.zip"
    backup_path = downloads_dir / backup_name

    try:
        with zipfile.ZipFile(backup_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in PROJECT_ROOT.rglob("*"):
                if path.is_dir():
                    continue
                rel_parts = path.relative_to(PROJECT_ROOT).parts
                if rel_parts[0] in BACKUP_EXCLUDE_DIRS:
                    continue
                if path.name.endswith(BACKUP_EXCLUDE_SUFFIXES) or path.name == ".DS_Store":
                    continue
                zf.write(path, arcname=str(Path(*rel_parts)))
    except OSError as exc:
        return jsonify({"error": f"Backup failed: {exc}"}), 500

    size_mb = round(backup_path.stat().st_size / (1024 * 1024), 2)
    return jsonify({"ok": True, "filename": backup_name, "path": str(backup_path), "size_mb": size_mb})


@app.route("/api/debug/models", methods=["GET"])
def api_debug_models():
    return jsonify({"models": mlx_debug.list_available_models()})


@app.route("/api/debug/start", methods=["POST"])
def api_debug_start():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    max_new_tokens = int(data.get("max_new_tokens") or 300)
    temperature = data.get("temperature")
    seed = data.get("seed")
    model_key = (data.get("model") or "").strip() or None
    system_prompt = (data.get("systemPrompt") or "").strip()
    use_rag = data.get("useRag", False)
    allowed_documents = data.get("documents")

    if not prompt:
        return jsonify({"error": "Prompt is empty."}), 400

    rag_context = None
    if use_rag:
        try:
            matches = [m for m in rag.search(prompt) if m["score"] >= RAG_SCORE_THRESHOLD]
            if allowed_documents is not None:
                matches = [m for m in matches if m["source"] in allowed_documents]
        except Exception:
            matches = []
        if matches:
            rag_context = "\n\n".join(f"[{m['source']}]\n{m['text']}" for m in matches)

    try:
        session_id = mlx_debug.create_session(
            prompt, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed, model_key=model_key,
            system_prompt=system_prompt or None, rag_context=rag_context,
        )
        session = mlx_debug.get_session(session_id)
        step = session.next_step()
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    return jsonify({"session_id": session_id, "step": step, "done": False})


@app.route("/api/debug/next", methods=["POST"])
def api_debug_next():
    data = request.get_json(silent=True) or {}
    session_id = (data.get("session_id") or "").strip()
    session = mlx_debug.get_session(session_id)
    if session is None:
        return jsonify({"error": "Debug session not found."}), 404

    try:
        step = session.next_step()
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    if step is None:
        mlx_debug.end_session(session_id)
        return jsonify({"step": None, "done": True})

    return jsonify({"step": step, "done": False})


@app.route("/api/debug/skip_layers", methods=["POST"])
def api_debug_skip_layers():
    data = request.get_json(silent=True) or {}
    session_id = (data.get("session_id") or "").strip()
    session = mlx_debug.get_session(session_id)
    if session is None:
        return jsonify({"error": "Debug session not found."}), 404

    try:
        step = session.skip_to_last_layer()
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    if step is None:
        mlx_debug.end_session(session_id)
        return jsonify({"step": None, "done": True})

    return jsonify({"step": step, "done": False})


@app.route("/api/debug/stop", methods=["POST"])
def api_debug_stop():
    data = request.get_json(silent=True) or {}
    session_id = (data.get("session_id") or "").strip()
    session = mlx_debug.get_session(session_id)
    if session is None:
        return jsonify({"error": "Debug session not found."}), 404

    try:
        text = session.finish_fast()
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    finally:
        mlx_debug.end_session(session_id)

    return jsonify({"text": text})


@app.route("/api/conversations", methods=["GET"])
def api_list_conversations():
    return jsonify({"conversations": storage.list_conversations()})


@app.route("/api/conversations", methods=["POST"])
def api_create_conversation():
    data = request.get_json(silent=True) or {}
    model = (data.get("model") or MODEL_NAME).strip()
    system_prompt = (data.get("systemPrompt") or "").strip()
    temperature = data.get("temperature")
    seed = data.get("seed")
    conversation = storage.create_conversation(model, system_prompt, temperature, seed)
    return jsonify(conversation)


@app.route("/api/conversations/<conversation_id>", methods=["GET"])
def api_get_conversation(conversation_id):
    conversation = storage.get_conversation(conversation_id)
    if conversation is None:
        return jsonify({"error": "Conversation not found."}), 404
    return jsonify(conversation)


@app.route("/api/conversations/<conversation_id>", methods=["PUT"])
def api_update_conversation(conversation_id):
    data = request.get_json(silent=True) or {}
    messages = data.get("messages") or []
    model = (data.get("model") or MODEL_NAME).strip()
    system_prompt = (data.get("systemPrompt") or "").strip()
    temperature = data.get("temperature")
    seed = data.get("seed")

    conversation = storage.update_conversation(conversation_id, messages, model, system_prompt, temperature, seed)
    if conversation is None:
        return jsonify({"error": "Conversation not found."}), 404
    return jsonify(conversation)


@app.route("/api/conversations/<conversation_id>", methods=["DELETE"])
def api_delete_conversation(conversation_id):
    storage.delete_conversation(conversation_id)
    return jsonify({"ok": True})


if __name__ == "__main__":
    # Ollama itself is started lazily, on first actual use (see
    # ollama_client.py) - not here, so the app still starts fine on a
    # machine that only has the MLX "Debug LLM" tab set up, without the
    # external `ollama` CLI installed at all.
    AGENT_WORKSPACE_PATH.mkdir(exist_ok=True)
    # 5000 is also used by macOS's AirPlay Receiver (ControlCenter), which
    # randomly steals some connections and returns 403 - use a free port instead.
    # threaded=True so a long-running /api/agent stream doesn't block /api/chat
    # (and vice versa) - without it the dev server handles one request at a time.
    app.run(host="127.0.0.1", port=5050, debug=True, threaded=True)
