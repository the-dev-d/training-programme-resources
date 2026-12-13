"""Trip planner agent whose tools ALL come from an MCP server.

Compare with 05_multi_tool_agent: same tools, same agent. The difference is
WHERE the tools live:

    05:  agent.py  --(python function call)-->  tools in the same file
    10:  agent.py  --(MCP over stdin/stdout)-->  tools_server.py (separate process)

The agent file contains no tool code at all. It asks the server
"what tools do you have?" and gets names, descriptions and arguments back.

Example question:
    I'm going to Tokyo next Friday for 3 nights. What will the weather be like,
    and what's a typical mid-range hotel price there? Give me the total in INR.

Keys go in .env (the shared one in the parent folder works):
    GEMINI_TOKEN=...      https://aistudio.google.com/apikey
    TAVILY_API_KEY=...    https://tavily.com

Usage:
    uv run agent.py
"""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

MODEL = "gemini-3.5-flash-lite"

# 1. Tell the client how to reach our MCP server.
#    "stdio" = start it as a child process and talk over stdin/stdout.
client = MultiServerMCPClient(
    {
        "trip-tools": {
            "transport": "stdio",
            "command": sys.executable,  # the same Python that runs this file
            "args": [str(Path(__file__).parent / "tools_server.py")],
            "env": dict(os.environ),  # pass TAVILY_API_KEY etc. to the server
        }
    }
)

SYSTEM_PROMPT = """You are a trip planning assistant. Chain tools step by step:
use get_today for relative dates, get_weather for forecasts, web_search for prices,
calculator for ALL maths and convert_currency for ALL currency conversions.
Never guess numbers. Finish with a short answer and the source URLs."""


async def main() -> None:
    # 2. Ask the server for its tools. They arrive as normal LangChain tools.
    tools = await client.get_tools()
    print("Tools from MCP server:", [t.name for t in tools])

    # 3. Build the agent exactly like before.
    agent = create_agent(
        model=ChatGoogleGenerativeAI(model=MODEL, api_key=os.environ["GEMINI_TOKEN"]),
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
    )

    while True:
        question = input("\nYou ▶ ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        # MCP tools are async, so we use ainvoke instead of invoke.
        result = await agent.ainvoke({"messages": [("user", question)]})
        for msg in result["messages"]:
            for call in getattr(msg, "tool_calls", []):
                print(f"  tool call: {call['name']}({call['args']})")
        print("\nAI ▶", result["messages"][-1].text)


asyncio.run(main())
