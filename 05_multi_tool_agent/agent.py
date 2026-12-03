"""Trip planner: a ReAct agent that has to chain several tools to answer.

Example question:
    I'm going to Tokyo next Friday for 3 nights. What will the weather be like,
    and what's a typical mid-range hotel price there? Give me the total in INR.

Expected tool chain (each step needs the previous result):
    get_today -> get_weather -> web_search -> calculator -> convert_currency -> answer

Tools and what backs them:
    get_today          local (datetime)
    calculator         local (safe arithmetic only)
    get_weather        Open-Meteo        free, no key
    convert_currency   Frankfurter (ECB) free, no key
    web_search         Tavily            free tier, needs TAVILY_API_KEY

Usage:
    export TAVILY_API_KEY=tvly-...     # fish: set -x TAVILY_API_KEY tvly-...
    uv run agent.py                    # qwen3.5:4b
    uv run agent.py qwen3.5:9b         # smarter, slower; better at long chains
"""

import ast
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
from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.runtime import Runtime

# MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:4b"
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
for noisy in ("httpx", "urllib3"):  # HTTP client request logs
    logging.getLogger(noisy).setLevel(logging.WARNING)
log_graph = logging.getLogger("graph")
log_model = logging.getLogger("model")
log_tool = logging.getLogger("tool")
log_agent = logging.getLogger("agent")


def ask_human() -> str:
    return input(f"\n{BOLD}{GREEN}You ▶{RESET} ").strip()


def show_ai(text: str) -> None:
    print(f"\n{BOLD}{CYAN}AI ▶{RESET} {text}")


if not os.environ.get("TAVILY_API_KEY"):
    sys.exit("TAVILY_API_KEY is not set. Get a free key at https://tavily.com")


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


TOOLS = [get_today, get_weather, web_search, calculator, convert_currency]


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

SYSTEM_PROMPT = """You are a trip planning assistant. Answer by chaining tools step by step:
1. If the question uses a relative date, call get_today first to find the exact dates.
2. Use get_weather for forecasts, web_search for prices and facts.
3. Use calculator for ALL maths, and convert_currency for ALL currency conversions.
4. Use the output of one tool as the input to the next. Never guess numbers.
When you have everything, give a short, clear final answer with the key numbers
and cite the source URLs from web_search."""

log_graph.info("step 1/2: building ReAct agent on %s with tools: %s", MODEL, [t.name for t in TOOLS])

agent = create_agent(
    # model=ChatOllama(model=MODEL, reasoning=False),  # no thinking step, faster on CPU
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


def main() -> None:
    print(f"Trip planner on {MODEL}. Tools: {', '.join(t.name for t in TOOLS)}.")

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
            result = agent.invoke(
                {"messages": [HumanMessage(user_input)]}, {"recursion_limit": 25}
            )
            show_ai(result["messages"][-1].text.strip())
        except Exception as e:
            log_agent.error("agent error: %s", e)


if __name__ == "__main__":
    main()
