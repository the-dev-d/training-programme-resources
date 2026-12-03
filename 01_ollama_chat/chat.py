"""Simple stateless chat with a local Ollama model, built with LangChain.

Every prompt is sent on its own: no conversation history is kept,
so the model has no memory of earlier messages.

Usage:
    uv run chat.py                 # uses qwen3.5:4b
    uv run chat.py qwen3.5:2b      # pick another local model
"""

import logging
import sys
import time
import os

from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_TOKEN from .env

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI

# MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:4b"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.5-flash-lite"

# ---------------------------------------------------------------- logging & display
# Logs are dim; Human / AI messages are bold and coloured so they stand out.
DIM, BOLD, GREEN, CYAN, RESET = "\033[2m", "\033[1m", "\033[32m", "\033[36m", "\033[0m"

logging.basicConfig(
    level=logging.INFO,
    format=f"{DIM}%(asctime)s  [%(name)s]  %(message)s{RESET}",
    datefmt="%H:%M:%S",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
log_chain = logging.getLogger("chain")
log_model = logging.getLogger("model")


def ask_human() -> str:
    return input(f"\n{BOLD}{GREEN}You ▶{RESET} ").strip()


# ---------------------------------------------------------------- chain

log_chain.info("building chain: prompt -> ChatGoogleGenerativeAI(%s) -> plain text", MODEL)

# reasoning=False: skip the thinking step, much faster on CPU.
# llm = ChatOllama(model=MODEL, reasoning=False)
llm = ChatOllama(model=MODEL, api_key=os.environ["TOKEN"])

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant."),
        ("human", "{input}"),
    ]
)

def stream_reply(user_input: str):
    """Send one message to the model and yield the reply piece by piece.

    Only the current input goes in (no history), so it's stateless.
    """
    # 1. Fill the template -> a list of messages (system + human).
    messages = prompt.invoke({"input": user_input})

    # 2. Send the messages to the model and stream the answer back.
    for chunk in llm.stream(messages):
        # 3. Each chunk is a message object; .text is just its plain text.
        yield chunk.text


def main() -> None:
    print(f"Chatting with {MODEL} (stateless). Type 'exit' or Ctrl+D to quit.")
    while True:
        try:
            user_input = ask_human()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        log_chain.info("step 1/3: filling prompt template (system + this message only, no history)")
        log_model.info("step 2/3: streaming reply from %s", MODEL)
        start = time.perf_counter()
        print(f"\n{BOLD}{CYAN}AI ▶{RESET} ", end="", flush=True)
        reply = ""
        try:
            for token in stream_reply(user_input):
                reply += token
                print(token, end="", flush=True)
            print()
            log_chain.info(
                "step 3/3: done (%d chars in %.1fs)", len(reply), time.perf_counter() - start
            )
        except Exception as e:
            print()
            log_model.error("model call failed: %s", e)


if __name__ == "__main__":
    main()
