"""MCP server: the same tools as 05_multi_tool_agent, served over MCP.

An MCP server is just a program that says "here are my tools" and runs them
when asked. Any MCP client (our agent, Claude Desktop, VS Code, ...) can use it.

You don't run this file yourself: agent.py starts it and talks to it over
stdin/stdout ("stdio" transport).

Try it on its own with the MCP Inspector:
    uv run mcp dev tools_server.py
"""

import ast
import logging
import operator
from datetime import date, timedelta

import httpx
from dotenv import load_dotenv
from langchain_tavily import TavilySearch
from mcp.server.fastmcp import FastMCP

load_dotenv()  # TAVILY_API_KEY
logging.getLogger("httpx").setLevel(logging.WARNING)

mcp = FastMCP("trip-tools", log_level="WARNING")  # hide per-request logs

# @mcp.tool() publishes a function as a tool.
# The function name, type hints and docstring become the tool's description.


@mcp.tool()
def get_today() -> str:
    """Get today's date and the next 7 days with weekday names.
    Call this first when the question says 'tomorrow', 'next Friday', etc."""
    today = date.today()
    days = [today + timedelta(days=i) for i in range(8)]
    return "\n".join(f"{d.strftime('%A')}: {d.isoformat()}" for d in days)


@mcp.tool()
def get_weather(city: str, start_date: str, end_date: str) -> str:
    """Get the daily weather forecast for a city.
    Dates are YYYY-MM-DD and must be within the next 16 days."""
    geo = httpx.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1},
    ).json()
    if not geo.get("results"):
        return f"City {city!r} not found."
    place = geo["results"][0]

    data = httpx.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": "auto",
            "start_date": start_date,
            "end_date": end_date,
        },
    ).json()
    if data.get("error"):
        return f"Weather API error: {data['reason']}"

    d = data["daily"]
    lines = [
        f"{day}: {lo}–{hi}°C, rain chance {rain}%"
        for day, hi, lo, rain in zip(
            d["time"], d["temperature_2m_max"],
            d["temperature_2m_min"], d["precipitation_probability_max"],
        )
    ]
    return f"Forecast for {place['name']}:\n" + "\n".join(lines)


tavily = TavilySearch(max_results=5)


@mcp.tool()
def web_search(query: str) -> str:
    """Search the web for facts you don't know, such as typical prices."""
    results = tavily.invoke({"query": query}).get("results", [])
    if not results:
        return f"No results for {query!r}."
    return "\n\n".join(f"{r['title']}\n{r['url']}\n{r['content']}" for r in results)


# Safe calculator: only numbers and + - * / ** are allowed (no eval()!).
OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
}


def evaluate(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return OPS[type(node.op)](evaluate(node.left), evaluate(node.right))
    if isinstance(node, ast.UnaryOp):
        return OPS[type(node.op)](evaluate(node.operand))
    raise ValueError("only numbers and + - * / ** are allowed")


@mcp.tool()
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. '15000 * 3'.
    Always use this for maths instead of calculating in your head."""
    return str(round(evaluate(ast.parse(expression, mode="eval").body), 2))


@mcp.tool()
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert money between currencies with today's rate.
    Currencies are 3-letter codes like JPY, INR, USD, EUR."""
    src, dst = from_currency.upper(), to_currency.upper()
    data = httpx.get(
        "https://api.frankfurter.dev/v1/latest",
        params={"base": src, "symbols": dst},
    ).json()
    rate = data["rates"][dst]
    return f"{amount} {src} = {round(amount * rate, 2)} {dst} (rate {rate})"


if __name__ == "__main__":
    mcp.run()  # default transport is stdio
