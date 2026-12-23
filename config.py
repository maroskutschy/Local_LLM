"""Edit these values to change what gets sent to Ollama."""

MODEL_NAME = "qwen3:4b"

PROMPT = "Kedy bude mat fil,m I Play Rocky premieru na Slovensku?"

OLLAMA_HOST = "http://localhost:11434"

# Seconds to wait for the Ollama server to come up after starting it.
STARTUP_TIMEOUT = 30

# Context window (in tokens) for the Ollama server. Applied whenever this app
# starts `ollama serve` itself, so it doesn't depend on shell env vars.
OLLAMA_CONTEXT_LENGTH = 8192

# RAG settings: drop files into the DOCUMENTS_DIR and they'll be searchable.
EMBED_MODEL = "nomic-embed-text"
DOCUMENTS_DIR = "documents"
RAG_CHUNK_SIZE = 1000
RAG_CHUNK_OVERLAP = 150
RAG_TOP_K = 4

# "Code" tab: the pi coding agent runs here, sandboxed to this folder.
AGENT_MODEL = "qwen3:4b"
AGENT_WORKSPACE_DIR = "agent_workspace"
