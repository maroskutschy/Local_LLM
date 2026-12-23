from config import MODEL_NAME, PROMPT
from ollama_client import ensure_ollama_running, send_prompt


def main() -> None:
    ensure_ollama_running()

    print(f"\nSending prompt to '{MODEL_NAME}':\n{PROMPT}\n")
    response = send_prompt(MODEL_NAME, PROMPT)

    print("Response:\n")
    print(response)


if __name__ == "__main__":
    main()
