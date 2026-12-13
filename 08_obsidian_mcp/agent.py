"""Multi-tool ReAct agent on Gemini + Obsidian notes over MCP.

Same tools as 05_multi_tool_agent, plus tools that read and write your
Obsidian vault. Those come from an MCP server instead of being written here.
The model is Google Gemini (cloud) instead of a local Ollama model.

Example questions:
    Research the history of the Python language and save it to my obsidian notes.
    I'm going to Tokyo next Friday for 3 nights. Plan the trip and save it to obsidian.
    What notes do I have about Tokyo?

Expected tool chain for "research X and save to obsidian":
    web_search -> (more web_search) -> vault_write -> answer

Tools and what backs them:
    get_today          local (datetime)
    calculator         local (safe arithmetic only)
    get_weather        Open-Meteo        free, no key
    convert_currency   Frankfurter (ECB) free, no key
    web_search         Tavily            free tier, needs TAVILY_API_KEY
    vault_* / search   Obsidian MCP      "Local REST API" plugin, needs OBSIDIAN_API_KEY

Keys go in .env:
    GEMINI_TOKEN=...                   https://aistudio.google.com/apikey
    TAVILY_API_KEY=tvly-...
    OBSIDIAN_MCP_URL=http://127.0.0.1:27123/mcp
    OBSIDIAN_API_KEY=...               Obsidian > Settings > Local REST API

Usage:
    uv run agent.py                    # gemini-3.5-flash-lite (cheapest tool-calling model)
    uv run agent.py gemini-3.8-flash      # smarter, pricier
"""

import ast
import asyncio
import logging
import operator
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

import httpx
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model, before_model
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_tavily import TavilySearch
from langgraph.runtime import Runtime

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.5-flash-lite"
GRAPH_FILE = Path(__file__).parent / "graph.png"
HTTP_TIMEOUT = 15  # seconds

# ---------------------------------------------------------------- logging & display
# Logs are dim; Human / AI messages are bold and coloured so they stand out.
DIM, BOLD, GREEN, CYAN, RESET = "\033[2m", "\033[1m", "\033[32m", "\033[36m", "\033[0m"

logging.basicConfig(
    level=logging.INFO,
    format=f"{DIM}%(asctime)s  [%(name)s]  %(message)s{RESET}",
    datefmt="%H:%M:%S",
)
for noisy in ("httpx", "urllib3", "mcp", "google_genai"):  # HTTP client / MCP request logs
    logging.getLogger(noisy).setLevel(logging.WARNING)
# Gemini ignores a few JSON-schema keys in the MCP tool definitions; hide those warnings.
logging.getLogger("langchain_google_genai._function_utils").setLevel(logging.ERROR)
log_graph = logging.getLogger("graph")
log_model = logging.getLogger("model")
log_tool = logging.getLogger("tool")
log_agent = logging.getLogger("agent")


def ask_human() -> str:
    return input(f"\n{BOLD}{GREEN}You ▶{RESET} ").strip()


def show_ai(text: str) -> None:
    print(f"\n{BOLD}{CYAN}AI ▶{RESET} {text}")


for key in ("GEMINI_TOKEN", "TAVILY_API_KEY", "OBSIDIAN_API_KEY"):
    if not os.environ.get(key):
        sys.exit(f"{key} is not set. Add it to .env (see the top of this file).")


# ---------------------------------------------------------------- tools


@tool
def get_today() -> str:
    """Get today's date and the dates of the next 7 days with weekday names.
    Call this first whenever the question mentions a relative date like
    'tomorrow', 'next Friday' or 'this weekend'."""
    today = date.today()
    log_tool.info("get_today: today is %s", today.isoformat())
    upcoming = "\n".join(
        f"  {(today + timedelta(days=i)).strftime('%A')}: {(today + timedelta(days=i)).isoformat()}"
        for i in range(1, 8)
    )
    return f"Today is {today.strftime('%A')} {today.isoformat()}.\nNext 7 days:\n{upcoming}"


# WMO weather codes used by Open-Meteo, grouped into plain words.
WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
    75: "heavy snow", 80: "rain showers", 81: "rain showers", 82: "violent rain showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail",
}


@tool
def get_weather(city: str, start_date: str, end_date: str) -> str:
    """Get the daily weather forecast for a city.
    Dates are YYYY-MM-DD and must be within the next 16 days.
    Use get_today first to work out the exact dates."""
    log_tool.info("get_weather: step 1/2 looking up coordinates for %r", city)
    try:
        geo = httpx.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            timeout=HTTP_TIMEOUT,
        ).json()
        if not geo.get("results"):
            log_tool.warning("get_weather: city %r not found", city)
            return f"City {city!r} not found. Try the English city name."
        place = geo["results"][0]

        log_tool.info(
            "get_weather: step 2/2 forecast for %s, %s (%s to %s)",
            place["name"], place.get("country", ""), start_date, end_date,
        )
        data = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "start_date": start_date,
                "end_date": end_date,
            },
            timeout=HTTP_TIMEOUT,
        ).json()
    except Exception as e:
        log_tool.error("get_weather: request failed: %s", e)
        return f"Weather lookup failed: {e}"

    if data.get("error"):
        log_tool.warning("get_weather: API error: %s", data.get("reason"))
        return f"Weather API error: {data.get('reason')}. Dates must be within the next 16 days."

    d = data["daily"]
    lines = [
        f"  {day}: {WEATHER_CODES.get(code, 'unknown')}, {lo}–{hi}°C, rain chance {rain}%"
        for day, code, hi, lo, rain in zip(
            d["time"], d["weather_code"], d["temperature_2m_max"],
            d["temperature_2m_min"], d["precipitation_probability_max"],
        )
    ]
    log_tool.info("get_weather: got %d days of forecast", len(lines))
    return f"Forecast for {place['name']}, {place.get('country', '')}:\n" + "\n".join(lines)


# Tavily: a search API built for LLM agents (clean JSON, no scraping).
tavily = TavilySearch(max_results=5, topic="general")


@tool
def web_search(query: str) -> str:
    """Search the web for facts you don't know, such as typical prices.
    Copy names exactly as the user spelled them."""
    log_tool.info("web_search: searching Tavily for %r", query)
    try:
        response = tavily.invoke({"query": query})
        if "error" in response:
            raise RuntimeError(response["error"])
        results = response.get("results", [])
    except Exception as e:  # no results, bad key or quota used up
        log_tool.warning("web_search: nothing returned: %s", e)
        results = []
    if not results:
        return f"No results for {query!r}. Try a broader or differently worded query."
    log_tool.info("web_search: got %d results", len(results))
    return "\n\n".join(f"{r['title']}\n{r['url']}\n{r['content']}" for r in results)


# Only plain arithmetic is allowed: no names, calls or attribute access.
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers and + - * / ** % are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. '15000 * 3'.
    Always use this for maths instead of calculating in your head."""
    log_tool.info("calculator: evaluating %r", expression)
    try:
        result = _eval(ast.parse(expression, mode="eval").body)
    except Exception as e:
        log_tool.warning("calculator: invalid expression: %s", e)
        return f"Invalid expression: {e}"
    log_tool.info("calculator: = %s", result)
    return str(round(result, 2))


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert an amount between currencies using today's exchange rate.
    Currencies are 3-letter codes like JPY, INR, USD, EUR."""
    src, dst = from_currency.upper(), to_currency.upper()
    log_tool.info("convert_currency: fetching %s -> %s rate from Frankfurter", src, dst)
    try:
        data = httpx.get(
            "https://api.frankfurter.dev/v1/latest",
            params={"base": src, "symbols": dst},
            timeout=HTTP_TIMEOUT,
        ).json()
        rate = data["rates"][dst]
    except Exception as e:
        log_tool.error("convert_currency: failed: %s", e)
        return f"Currency conversion failed for {src}->{dst}: {e}"
    converted = round(amount * rate, 2)
    log_tool.info("convert_currency: %s %s x %s = %s %s", amount, src, rate, converted, dst)
    return f"{amount} {src} = {converted} {dst} (rate {rate}, as of {data['date']})"


LOCAL_TOOLS = [get_today, get_weather, web_search, calculator, convert_currency]


# ---------------------------------------------------------------- obsidian tools (MCP)
# MCP (Model Context Protocol) is a standard way for an app to offer tools to an AI.
# The Obsidian "Local REST API" plugin runs an MCP server. We connect to it, and
# langchain-mcp-adapters turns each MCP tool into a normal LangChain tool.
# We never write these tools ourselves: their names, descriptions and arguments
# all come from the server.

mcp_client = MultiServerMCPClient(
    {
        "obsidian": {
            "transport": "streamable_http",
            "url": os.environ.get("OBSIDIAN_MCP_URL", "http://127.0.0.1:27123/mcp"),
            "headers": {"Authorization": f"Bearer {os.environ['OBSIDIAN_API_KEY']}"},
        }
    }
)

# The server offers ~20 tools, including risky ones like delete and run-command.
# We only hand the agent the few it needs to take notes.
OBSIDIAN_TOOL_NAMES = {"vault_list", "vault_read", "vault_write", "vault_append", "search_simple"}


async def load_obsidian_tools() -> list:
    log_tool.info("obsidian: connecting to MCP server")
    all_tools = await mcp_client.get_tools()
    picked = [t for t in all_tools if t.name in OBSIDIAN_TOOL_NAMES]
    log_tool.info("obsidian: server offers %d tools, using %d", len(all_tools), len(picked))
    return picked


TOOLS = LOCAL_TOOLS + asyncio.run(load_obsidian_tools())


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

SYSTEM_PROMPT = """You are a research assistant with access to the user's Obsidian notes.
Answer by chaining tools step by step:
1. If the question uses a relative date, call get_today first to find the exact dates.
2. Use get_weather for forecasts, web_search for prices and facts.
3. Use calculator for ALL maths, and convert_currency for ALL currency conversions.
4. Use the output of one tool as the input to the next. Never guess numbers.

Obsidian notes:
- When asked to research and save / take notes: FIRST gather the facts with
  web_search (and other tools if needed), THEN call vault_write ONCE with
  path "Research/<Topic>.md" and the full note as markdown:
    # <Topic>
    a short summary paragraph
    ## Key points   (bullet list)
    ## Sources      (bullet list of URLs from web_search)
- Use vault_append to add to an existing note.
- Use search_simple to find notes, vault_list to browse folders, vault_read to read a note.

When you are done, give a short, clear final answer. If you saved a note,
say its path."""

log_graph.info("step 1/2: building ReAct agent on %s with tools: %s", MODEL, [t.name for t in TOOLS])

agent = create_agent(
    model=ChatGoogleGenerativeAI(model=MODEL, api_key=os.environ["GEMINI_TOKEN"]),
    tools=TOOLS,
    system_prompt=SYSTEM_PROMPT,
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


async def main() -> None:
    print(f"Research agent on {MODEL}. Tools: {', '.join(t.name for t in TOOLS)}.")

    print("Type 'exit' to quit.")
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
            # recursion_limit caps the reason/act loop so a confused model can't spin forever.
            # MCP tools are async, so the agent must be called with ainvoke.
            result = await agent.ainvoke(
                {"messages": [HumanMessage(user_input)]}, {"recursion_limit": 25}
            )
            show_ai(result["messages"][-1].text.strip())
        except Exception as e:
            log_agent.error("agent error: %s", e)


if __name__ == "__main__":
    asyncio.run(main())
