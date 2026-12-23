# Local LLM

A local-first Flask app with three tabs:

- **Chat** - chat with a local model served by [Ollama](https://ollama.com), optionally grounded in your own documents (RAG).
- **Code** - a sandboxed coding agent (`pi_agent.py`) that can read/write files inside a chosen workspace folder, also backed by Ollama.
- **Debug LLM** - a step-by-step visualizer of a real forward pass through a local MLX model (Qwen3 4B or Gemma3 4B, 4-bit) - every number shown is read live from the actual running model, not simulated.

Chat and Code need Ollama. Debug LLM needs an MLX model downloaded locally and does **not** need Ollama at all - Ollama is started automatically, on demand, the first time something actually needs it (see `ollama_client.py`).

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Chat / Code tabs (Ollama)

1. Install [Ollama](https://ollama.com/download).
2. Pull the models used by `config.py`:
   ```bash
   ollama pull qwen3:4b          # chat + code agent (MODEL_NAME / AGENT_MODEL)
   ollama pull nomic-embed-text  # embeddings for RAG (EMBED_MODEL)
   ```
3. Run the app - Ollama itself gets started automatically on first use, you don't need to run `ollama serve` yourself:
   ```bash
   python app.py
   ```
4. Open `http://127.0.0.1:5050`.

Drop files into `documents/` (created automatically) and hit "Reindex" in the UI to make them searchable by Chat/Code's RAG context.

### Debug LLM tab (MLX)

This tab runs a model directly via [MLX](https://github.com/ml-explore/mlx) instead of Ollama, so the walkthrough can read out real intermediate activations (query/key/value tables, attention scores, RMSNorm, softmax, etc.) that Ollama's API never exposes.

Only runs on Apple Silicon.

The model weights (~2.5GB per model) aren't in this repo and aren't pulled automatically - download them once into `models_mlx/`:

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='mlx-community/Qwen3-4B-4bit', cache_dir='models_mlx')
"
```

(Swap the `repo_id` for `mlx-community/gemma-3-text-4b-it-4bit` to also enable the Gemma3 4B option - see `AVAILABLE_MODELS` in `mlx_debug.py`.)

Then run `python app.py`, open the **Debug LLM** tab, pick a prompt and model, and step through the forward pass one activation table at a time.

## Project layout

```
app.py              Flask routes for all three tabs
config.py            Models, RAG and agent settings - edit this to change what the app uses
ollama_client.py      Talks to Ollama's HTTP API, starts it on demand
mlx_debug.py          Debug LLM: manual, instrumented Qwen3/Gemma3 forward pass
pi_agent.py           The "Code" tab's sandboxed agent loop
rag.py                Document indexing/search for RAG
storage.py / agent_storage.py   Conversation / agent-session persistence (data/)
static/, templates/   Frontend (vanilla JS/CSS, one HTML page)
```

## Notes

- `data/` (chat history, agent sessions, RAG index) and `documents/` (your source files for RAG) are created/used at runtime and are not checked into this repo.
- `models_mlx/` (MLX model weights) is not checked in either - see the Debug LLM setup step above.
- The app's own `/api/backup` endpoint zips everything except `venv/`, `models_mlx/`, caches and editor config into a timestamped file in `~/Downloads` - a quick way to back up code + data + documents together without the huge, re-downloadable model weights.
