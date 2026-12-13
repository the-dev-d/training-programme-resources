"""A team of three agents, each with its own persona, wired together with LangGraph.

The team writes a short blog post about any topic:

    START -> RESEARCHER -> WRITER -> EDITOR --approved--> END
                             ^          |
                             +--fix it--+   (at most MAX_REVISIONS times)

    RESEARCHER  an agent with a web_search tool. Collects facts and sources.
    WRITER      turns the research notes into a short post. No tools.
    EDITOR      reviews the draft and either approves it or sends it back
                to the writer with feedback.

New LangGraph ideas here:
    State                    a shared dict every node can read and update
    add_node                 register a function (here: one agent) as a step
    add_edge                 "after this node, always go to that node"
    add_conditional_edges    "after this node, call a function to decide"

Compare with 09_planner_agent: there ONE agent did everything. Here each agent
has one job and a focused prompt, and the graph decides who works next.

Keys go in .env (the shared one in the parent folder works):
    GEMINI_TOKEN=...      https://aistudio.google.com/apikey
    TAVILY_API_KEY=...    https://tavily.com

Usage:
    uv run agent.py
"""

import os
import sys
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

load_dotenv()

MODEL = "gemini-3.5-flash-lite"
MAX_REVISIONS = 2  # how many times the editor may send the draft back
GRAPH_FILE = Path(__file__).parent / "graph.png"

for key in ("GEMINI_TOKEN", "TAVILY_API_KEY"):
    if not os.environ.get(key):
        sys.exit(f"{key} is not set. Add it to .env (see the top of this file).")

llm = ChatGoogleGenerativeAI(model=MODEL, api_key=os.environ["GEMINI_TOKEN"])


# ---------------------------------------------------------------- shared state
# Every node receives this dict and returns ONLY the keys it wants to change.


class TeamState(TypedDict):
    topic: str  # what the post is about (set by the user)
    research: str  # notes from the researcher
    draft: str  # latest version from the writer
    feedback: str  # the editor's comments ("" on the first draft)
    approved: bool  # the editor's verdict
    revisions: int  # how many drafts the writer has produced


# ---------------------------------------------------------------- persona 1: researcher
# A real agent: it decides on its own when and what to search.

researcher_agent = create_agent(
    model=llm,
    tools=[TavilySearch(max_results=3)],
    system_prompt="""You are a careful researcher. Use web search to collect 5 to 8
key facts about the topic. Return them as bullet points. Every bullet MUST end
with its source in the form (Source: https://...). Only include facts you found
in the search results.""",
)


def researcher(state: TeamState) -> dict:
    print("\n🔎 RESEARCHER is searching the web...")
    result = researcher_agent.invoke({"messages": [("human", state["topic"])]})
    notes = result["messages"][-1].text
    print(notes)
    return {"research": notes}


# ---------------------------------------------------------------- persona 2: writer
# No tools needed. Just a different system prompt = a different persona.

WRITER_PROMPT = """You are a friendly tech blogger writing for students.
Write a short blog post (about 200 words) with a catchy title.
Use ONLY the facts in the research notes. End with a "Sources" list of the URLs you used.
If the editor gave feedback, rewrite the draft to address every point."""


def writer(state: TeamState) -> dict:
    print(f"\n✍️  WRITER is writing draft {state['revisions'] + 1}...")
    request = f"Topic: {state['topic']}\n\nResearch notes:\n{state['research']}"
    if state["feedback"]:
        request += f"\n\nYour previous draft:\n{state['draft']}"
        request += f"\n\nEditor's feedback:\n{state['feedback']}"
    draft = llm.invoke([("system", WRITER_PROMPT), ("human", request)]).text
    print(draft)
    return {"draft": draft, "revisions": state["revisions"] + 1}


# ---------------------------------------------------------------- persona 3: editor
# Structured output: the editor must answer with a yes/no plus comments,
# so the graph can make a decision from it.


class Review(BaseModel):
    approved: bool = Field(description="True if the post is ready to publish.")
    feedback: str = Field(description="Concrete changes needed. Empty if approved.")


EDITOR_PROMPT = """You are a strict but fair editor. Check the blog post for:
- every fact is supported by the research notes (no made-up claims)
- clear and simple language for students
- a title, about 200 words, and a Sources list with real URLs from the research notes
Approve it only if all checks pass. Otherwise list the exact changes needed."""

editor_llm = llm.with_structured_output(Review)


def editor(state: TeamState) -> dict:
    print("\n🧐 EDITOR is reviewing...")
    request = f"Research notes:\n{state['research']}\n\nBlog post:\n{state['draft']}"
    review = editor_llm.invoke([("system", EDITOR_PROMPT), ("human", request)])
    print("Approved ✅" if review.approved else f"Changes requested ❌\n{review.feedback}")
    return {"approved": review.approved, "feedback": review.feedback}


# ---------------------------------------------------------------- routing
# Called after the editor. Returns the NAME of the next node.


def after_editor(state: TeamState) -> str:
    if state["approved"]:
        return END
    if state["revisions"] >= MAX_REVISIONS:
        print(f"\n(Stopping after {MAX_REVISIONS} drafts.)")
        return END
    return "writer"


# ---------------------------------------------------------------- build the graph

graph = StateGraph(TeamState)

graph.add_node("researcher", researcher)
graph.add_node("writer", writer)
graph.add_node("editor", editor)

graph.add_edge(START, "researcher")
graph.add_edge("researcher", "writer")
graph.add_edge("writer", "editor")
graph.add_conditional_edges("editor", after_editor, ["writer", END])

team = graph.compile()


def save_graph() -> None:
    """Save a picture of the graph (rendered by the mermaid.ink web service)."""
    try:
        team.get_graph().draw_mermaid_png(output_file_path=str(GRAPH_FILE))
        print(f"Graph saved to {GRAPH_FILE.name}")
    except Exception:
        GRAPH_FILE.with_suffix(".mmd").write_text(team.get_graph().draw_mermaid())
        print("PNG render failed; saved Mermaid source to graph.mmd instead")


def main() -> None:
    save_graph()
    topic = input("\nWhat should the team write about? ▶ ").strip()
    final = team.invoke(
        {"topic": topic, "research": "", "draft": "", "feedback": "", "approved": False, "revisions": 0}
    )
    print("\n" + "=" * 60 + "\nFINAL POST\n" + "=" * 60)
    print(final["draft"])


if __name__ == "__main__":
    main()
