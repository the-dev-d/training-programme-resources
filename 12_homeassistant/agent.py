"""Smart home agent: Gemini controls Home Assistant over MCP, and talks back.

Home Assistant has a built-in MCP server. Every device you expose to Assist
(lights, switches, sensors, climate...) becomes something the AI can read
or control. We write no tool code here: the tools come from Home Assistant.

    agent.py  --(MCP over HTTP)-->  Home Assistant  -->  your devices

The answers are spoken out loud with ElevenLabs (see voice.py). The AI writes
[audio tags] like [sarcastic] or [sighs] into its answers, and ElevenLabs acts
them out instead of reading them.

To feel fast, every question runs through a small LangGraph graph:

                 ┌──> acknowledge ──┐   says "Switching it off, sir..." straight away
    question ────┤                  ├──> respond
                 └──> act ──────────┘   the agent uses the MCP tools at the same time

    acknowledge : a quick, optimistic reply ("Changing...", "Checking...") that
                  is spoken while the real work is still happening.
    act         : the LangChain agent that calls Home Assistant.
    respond     : runs once BOTH are done. Speaks the result, or, if something
                  failed, prints the failure (no speech for failures, for now).

Example questions:
    What lights are on right now?
    Turn off the living room light.
    What's the temperature in the bedroom?

Setup in Home Assistant (once):
    1. Settings > Devices & services > Add integration > "Model Context Protocol Server"
    2. Settings > Voice assistants > Expose: pick which devices the AI may use
    3. Your profile > Security > Long-lived access tokens > Create token

Keys go in .env (the shared one in the parent folder works):
    GEMINI_TOKEN=...       https://aistudio.google.com/apikey
    HA_TOKEN=...           the long-lived access token from step 3
    ELEVENLABS_API_KEY=... https://elevenlabs.io/app/settings/api-keys
    HA_MCP_URL=...         optional, defaults to http://localhost:8123/api/mcp/assist

Usage:
    uv run agent.py
"""

import asyncio
import os
import sys
from typing import TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, StateGraph

from voice import speak

load_dotenv()

MODEL = "gemini-3.5-flash-lite"
HA_MCP_URL = os.environ.get("HA_MCP_URL", "http://localhost:8123/api/mcp/assist")

for key in ("GEMINI_TOKEN", "HA_TOKEN", "ELEVENLABS_API_KEY"):
    if not os.environ.get(key):
        sys.exit(f"{key} is not set. Add it to .env (see the top of this file).")

llm = ChatGoogleGenerativeAI(model=MODEL, api_key=os.environ["GEMINI_TOKEN"])

# ---------------------------------------------------------------------------
# 1. The agent: Gemini + the tools Home Assistant gives us over MCP.
# ---------------------------------------------------------------------------

# Tell the client how to reach Home Assistant's MCP server.
# "streamable_http" = talk to a server that is already running, over HTTP.
# The token proves to Home Assistant that we are allowed in.
client = MultiServerMCPClient(
    {
        "home-assistant": {
            "transport": "streamable_http",
            "url": HA_MCP_URL,
            "headers": {"Authorization": f"Bearer {os.environ['HA_TOKEN']}"},
        }
    }
)

# Ask Home Assistant for its tools. They arrive as normal LangChain tools.
tools = asyncio.run(client.get_tools())
print("Tools from Home Assistant:", [t.name for t in tools])

VOICE_STYLE = """Your words are spoken out loud by a British male voice (ElevenLabs), so:
- Speak like a polished, witty British AI butler: calm, precise, a little dry humour.
- Keep it short. No lists, no markdown, no emojis.
- Add ElevenLabs audio tags in square brackets to bring the voice to life.
  They are acted out, not read aloud. Use one or two, such as
  [calm], [curious], [sarcastic], [excited], [whispers], [sighs], [laughs softly]."""

AGENT_PROMPT = f"""You are a smart home assistant connected to Home Assistant.
Before answering about devices, call GetLiveContext to see what exists and its
current state. Use the exact device and area names you find there.
Only change a device when the user asks you to.

The user has ALREADY heard you say you are on it, so do not repeat that.
Just give the result in one short sentence.
Example: [calm] Done. The living room is now in darkness. [sarcastic] Very atmospheric, sir.

{VOICE_STYLE}"""

agent = create_agent(model=llm, tools=tools, system_prompt=AGENT_PROMPT)

ACK_PROMPT = f"""You are the voice of a smart home assistant.
The user just asked for something. You do NOT do it yourself: another part of
the system is doing it right now. Reply with ONE short, optimistic sentence
saying what is being done, in the present tense ("Switching off...",
"Checking...", "Looking up..."). Never say it is already done.
Example: [calm] Switching off the living room light, sir.

{VOICE_STYLE}"""

# ---------------------------------------------------------------------------
# 2. The graph. The "state" is the shared notebook every step reads and writes.
# ---------------------------------------------------------------------------


class State(TypedDict, total=False):
    question: str  # what the user asked
    ack: str  # the quick optimistic reply
    answer: str  # the agent's final answer (if it worked)
    error: str  # what went wrong (if it failed)


async def acknowledge(state: State) -> State:
    """Quickly say what we are about to do, while the agent works."""
    reply = await llm.ainvoke([("system", ACK_PROMPT), ("user", state["question"])])
    ack = reply.text
    print("\nAI ▶", ack)
    # speak() blocks until the audio finishes, so we run it in a separate
    # thread. That way the agent keeps working while this is playing.
    await asyncio.to_thread(speak, ack)
    return {"ack": ack}


async def act(state: State) -> State:
    """Run the agent: it calls the Home Assistant tools to do the real work."""
    try:
        result = await agent.ainvoke({"messages": [("user", state["question"])]})
    except Exception as e:  # e.g. Home Assistant is unreachable
        return {"error": f"{type(e).__name__}: {e}"}

    tool_results = []
    for msg in result["messages"]:
        for call in getattr(msg, "tool_calls", []):
            print(f"  tool call: {call['name']}({call['args']})")
        if msg.type == "tool":
            tool_results.append(msg)

    # A tool can fail without crashing, e.g. "device not found". Then its result
    # is marked status="error". If the LAST tool call failed, the task failed.
    if tool_results and tool_results[-1].status == "error":
        return {"error": tool_results[-1].text}

    return {"answer": result["messages"][-1].text}


async def respond(state: State) -> State:
    """Runs after BOTH acknowledge and act are done: give the final result."""
    if state.get("error"):
        # For now, failures are only printed, not spoken.
        print("\n  FAILED:", state["error"])
    else:
        print("\nAI ▶", state["answer"])
        # await asyncio.to_thread(speak, state["answer"])
    return {}


graph = StateGraph(State)
graph.add_node("acknowledge", acknowledge)
graph.add_node("act", act)
graph.add_node("respond", respond)

# Two edges leave START, so acknowledge and act run AT THE SAME TIME.
graph.add_edge(START, "acknowledge")
graph.add_edge(START, "act")
# respond waits until both of them have finished.
graph.add_edge(["acknowledge", "act"], "respond")
graph.add_edge("respond", END)

app = graph.compile()


# ---------------------------------------------------------------------------
# 3. Chat loop.
# ---------------------------------------------------------------------------


async def main() -> None:
    while True:
        question = input("\nYou ▶ ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        await app.ainvoke({"question": question})


asyncio.run(main())
