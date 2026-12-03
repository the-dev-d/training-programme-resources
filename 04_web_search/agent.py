"""Basic ReAct agent with a web search tool.

The agent loops:  model -> (tool call?) -> web_search -> model -> ... -> answer
Right after the graph is created, its architecture is saved to graph.png.

Needs a Tavily API key (free tier at https://tavily.com):
    export TAVILY_API_KEY=tvly-...

Usage:
    uv run agent.py               # qwen3.5:4b
    uv run agent.py qwen3.5:2b
"""

import logging
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model, before_model
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.runtime import Runtime

# MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:4b"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.5-flash-lite"
GRAPH_FILE = Path(__file__).parent / "graph.png"

# ---------------------------------------------------------------- logging & display
# Logs are dim; Human / AI messages are bold and coloured so they stand out.
DIM, BOLD, GREEN, CYAN, RESET = "\033[2m", "\033[1m", "\033[32m", "\033[36m", "\033[0m"

logging.basicConfig(
    level=logging.INFO,
    format=f"{DIM}%(asctime)s  [%(name)s]  %(message)s{RESET}",
    datefmt="%H:%M:%S",
)
for noisy in ("httpx", "urllib3"):  # HTTP clients used by Ollama and Tavily
    logging.getLogger(noisy).setLevel(logging.WARNING)
log_graph = logging.getLogger("graph")
log_model = logging.getLogger("model")
log_tool = logging.getLogger("tool")
log_agent = logging.getLogger("agent")


def ask_human() -> str:
    return input(f"\n{BOLD}{GREEN}You ▶{RESET} ").strip()


def show_ai(text: str) -> None:
    print(f"\n{BOLD}{CYAN}AI ▶{RESET} {text}")


# ---------------------------------------------------------------- tool


if not os.environ.get("TAVILY_API_KEY", "tvly-3ps98C-DFRGCIC7Jr3hZL1lSgPhjTLFBbIl8FUTenIMGqiNcs"):
    sys.exit("TAVILY_API_KEY is not set. Get a free key at https://tavily.com")

# Tavily is a search API built for LLM agents: returns clean JSON, no scraping.
tavily = TavilySearch(max_results=8, topic="general")


@tool
def web_search(query: str) -> str:
    """Search the web for current information.
    Input is a search query. Copy names exactly as the user spelled them."""
    log_tool.info("act: searching Tavily for %r", query)
    try:
        response = tavily.invoke({"query": query})
        if "error" in response:
            raise RuntimeError(response["error"])
        results = response.get("results", [])
    except Exception as e:  # raised on no results, bad key or quota used up
        log_tool.warning("observe: Tavily returned nothing: %s", e)
        results = []
    if not results:
        # Tell the model what to do next instead of letting it give up.
        return (
            f"No results for {query!r}. Check the spelling against the user's message "
            "and search again, or try a broader query."
        )
    log_tool.info("observe: got %d results, sending back to model", len(results))
    return "\n\n".join(f"{r['title']}\n{r['url']}\n{r['content']}" for r in results)


# ---------------------------------------------------------------- ReAct loop logging


@before_model
def log_reason(state: AgentState, runtime: Runtime) -> None:
    loop = sum(isinstance(m, AIMessage) for m in state["messages"]) + 1
    log_model.info("loop %d - reason: %s thinking over %d messages", loop, MODEL, len(state["messages"]))


@after_model
def log_decision(state: AgentState, runtime: Runtime) -> None:
    reply = state["messages"][-1]
    if reply.tool_calls:
        for call in reply.tool_calls:
            log_model.info("decided to call tool %s(%s)", call["name"], call["args"])
    else:
        log_model.info("decided no more tools needed -> final answer")


# ---------------------------------------------------------------- agent

log_graph.info("step 1/2: building ReAct agent graph on %s with tools: [web_search]", MODEL)

agent = create_agent(
    # model=ChatOllama(model=MODEL, reasoning=False),  # no thinking step, faster on CPU
    model=ChatGoogleGenerativeAI(model=MODEL, api_key=os.environ["GEMINI_TOKEN"]),
    tools=[web_search],
    system_prompt=(
        "You are a helpful assistant. Use the web_search tool for anything recent "
        "or that you are unsure about. Use the exact spelling of names from the "
        "user's message in your search query. If a search finds nothing, fix the "
        "query and search again before giving up.\n"
        "When answering from search results:\n"
        "- Give ONE confident answer based on the results that match the query exactly.\n"
        "- Prefer personal websites, LinkedIn, GitHub and official pages over aggregators.\n"
        "- Ignore results about other people or things with similar names; do not list them.\n"
        "- Do not hedge or pad the answer. Keep it short and cite the source URLs."
    ),
    middleware=[log_reason, log_decision],
)


def save_graph() -> None:
    """Save the agent's LangGraph architecture as an image."""
    log_graph.info("step 2/2: saving graph architecture image")
    graph = agent.get_graph()
    try:
        # Renders via the mermaid.ink web service (sends only the graph structure).
        graph.draw_mermaid_png(output_file_path=str(GRAPH_FILE))
        log_graph.info("graph saved to %s", GRAPH_FILE.name)
    except Exception as e:
        mmd = GRAPH_FILE.with_suffix(".mmd")
        mmd.write_text(graph.draw_mermaid())
        log_graph.warning("PNG render failed (%s); saved Mermaid source to %s", e, mmd.name)


save_graph()


def main() -> None:
    print(f"ReAct agent on {MODEL} with web search. Type 'exit' to quit.")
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
        try:
            result = agent.invoke({"messages": [HumanMessage(user_input)]})
            show_ai(result["messages"][-1].text.strip())
        except Exception as e:
            log_agent.error("agent error: %s", e)


if __name__ == "__main__":
    main()
