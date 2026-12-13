"""Plan-and-execute agent: it plans a task first, then carries it out with tools.

    your task
      -> PLANNER  (one LLM call)      writes a numbered step-by-step plan
      -> YOU      approve the plan    press Enter, or type feedback to re-plan
      -> EXECUTOR (ReAct agent)       works through the steps with tools:
             update_plan   mark a step in_progress / done / failed
             run_shell     run any shell command
             run_python    run a Python script
             write_file    save a file in the workspace
             read_file     read a file
             web_search    search the web (Tavily)
      -> final summary + plan status

Agentic patterns shown here:
    plan-then-execute    a separate planning step keeps long tasks on track
    human-in-the-loop    you approve (or change) the plan before it runs
    progress tracking    the agent ticks off steps with update_plan
    self-correction      errors go back to the model so it can fix and retry
    guard rails          timeouts, output size limits, a step limit and a
                         workspace/ folder where the agent does its work

Example tasks:
    Download https://people.sc.fsu.edu/~jburkardt/data/csv/airtravel.csv and
    tell me which month had the most passengers in 1960.
    Find the 5 biggest files in my home folder.
    Write a Python script that generates 20 fake users as JSON, then count
    how many are older than 30.

Keys go in .env (the shared one in the parent folder works):
    GEMINI_TOKEN=...      https://aistudio.google.com/apikey
    TAVILY_API_KEY=...    https://tavily.com

Usage:
    uv run agent.py                       # gemini-3.5-flash-lite
    uv run agent.py gemini-3.8-flash      # smarter, pricier
"""

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_TOKEN and TAVILY_API_KEY from .env

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import after_model, before_model
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.5-flash-lite"
HERE = Path(__file__).parent
WORKSPACE = HERE / "workspace"  # the agent's working folder
GRAPH_FILE = HERE / "graph.png"
TIMEOUT = 120  # seconds a command or script may run
MAX_OUTPUT = 4000  # characters of output sent back to the model
STEP_LIMIT = 100 # max reason/act loops for one task

WORKSPACE.mkdir(exist_ok=True)

for key in ("GEMINI_TOKEN", "TAVILY_API_KEY"):
    if not os.environ.get(key):
        sys.exit(f"{key} is not set. Add it to .env (see the top of this file).")

# ---------------------------------------------------------------- logging & display
# Logs are dim; Human / AI messages are bold and coloured so they stand out.
DIM, BOLD, GREEN, CYAN, YELLOW, RED, RESET = (
    "\033[2m", "\033[1m", "\033[32m", "\033[36m", "\033[33m", "\033[31m", "\033[0m"
)

logging.basicConfig(
    level=logging.INFO,
    format=f"{DIM}%(asctime)s  [%(name)s]  %(message)s{RESET}",
    datefmt="%H:%M:%S",
)
for noisy in ("httpx", "httpx2", "urllib3", "google_genai"):  # HTTP request logs
    logging.getLogger(noisy).setLevel(logging.WARNING)
log_planner = logging.getLogger("planner")
log_model = logging.getLogger("model")
log_tool = logging.getLogger("tool")
log_agent = logging.getLogger("agent")


def ask_human(prompt: str = "You") -> str:
    return input(f"\n{BOLD}{GREEN}{prompt} ▶{RESET} ").strip()


def show_ai(text: str) -> None:
    print(f"\n{BOLD}{CYAN}AI ▶{RESET} {text}")


def llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=MODEL, api_key=os.environ["GEMINI_TOKEN"])


# ---------------------------------------------------------------- the plan
# The plan is a simple list shared by the planner, the update_plan tool and the display.

PLAN: list[dict] = []  # [{"step": "...", "status": "todo"}, ...]
STATUS_ICON = {"todo": "[ ]", "in_progress": "[~]", "done": "[x]", "failed": "[!]"}


def show_plan() -> None:
    print(f"\n{BOLD}Plan:{RESET}")
    for i, item in enumerate(PLAN, start=1):
        print(f"  {STATUS_ICON[item['status']]} {i}. {item['step']}")


class Plan(BaseModel):
    """A step-by-step plan for a task."""

    steps: list[str] = Field(description="Short, concrete steps, in order. Usually 2 to 6.")


PLANNER_PROMPT = f"""You are a planner. Break the user's task into a short list of concrete steps
that an assistant can carry out with these tools:
- run_shell: run a shell command (Linux, bash). Good for files, folders, downloads (curl), system info.
- run_python: run a Python script. Good for data parsing, maths, CSV/JSON work.
- write_file / read_file: save or read files.
- web_search: look things up on the web.
The working folder is {WORKSPACE}.
Each step should be one clear action. The last step is usually "Report the result to the user".
Do not carry out the task yourself, only plan it."""

planner = llm().with_structured_output(Plan)


def make_plan(task: str, feedback: str = "") -> None:
    log_planner.info("planning with %s", MODEL)
    request = f"Task: {task}"
    if feedback:
        request += f"\n\nThe user rejected the previous plan with this feedback: {feedback}"
    plan = planner.invoke([("system", PLANNER_PROMPT), ("human", request)])
    PLAN.clear()
    PLAN.extend({"step": step, "status": "todo"} for step in plan.steps)
    log_planner.info("plan has %d steps", len(PLAN))


# ---------------------------------------------------------------- running things


def show_run(kind: str, content: str) -> None:
    """Print what the agent is about to run, so you can follow along."""
    print(f"\n{YELLOW}{BOLD}Running {kind}:{RESET}\n{YELLOW}{content}{RESET}")


def run_process(args: list[str]) -> str:
    """Run a process in the workspace and return its output (trimmed)."""
    try:
        done = subprocess.run(
            args, cwd=WORKSPACE, capture_output=True, text=True, timeout=TIMEOUT
        )
    except subprocess.TimeoutExpired:
        return f"Timed out after {TIMEOUT}s. Try something smaller or faster."
    output = (done.stdout + done.stderr).strip() or "(no output)"
    if len(output) > MAX_OUTPUT:
        # Keep the start and the end: errors usually show up at the end.
        output = output[: MAX_OUTPUT // 2] + "\n... (output trimmed) ...\n" + output[-MAX_OUTPUT // 2 :]
    return f"exit code {done.returncode}\n{output}"


# ---------------------------------------------------------------- tools


@tool
def update_plan(step_number: int, status: Literal["in_progress", "done", "failed"]) -> str:
    """Mark a plan step as in_progress (starting it), done, or failed.
    Call this when you start a step and again when you finish it."""
    if not 1 <= step_number <= len(PLAN):
        return f"There is no step {step_number}. The plan has {len(PLAN)} steps."
    PLAN[step_number - 1]["status"] = status
    log_tool.info("update_plan: step %d -> %s", step_number, status)
    show_plan()
    return f"Step {step_number} is now {status}."


@tool
def run_shell(command: str) -> str:
    """Run a bash shell command and return its exit code and output.
    Runs inside the workspace folder. Use it for files, folders, downloads (curl),
    installed programs and system information. Do not run interactive commands."""
    show_run("a shell command", f"$ {command}")
    log_tool.info("run_shell: %s", command)
    result = run_process(["bash", "-c", command])
    log_tool.info("run_shell: %s", result.splitlines()[0])
    return result


@tool
def run_python(code: str) -> str:
    """Run a complete Python script and return its exit code and output.
    Use it for data parsing, maths, CSV / JSON processing. pandas is installed.
    The script runs inside the workspace folder. Use print() to show results."""
    show_run("a Python script", code)
    script = WORKSPACE / "_agent_script.py"
    script.write_text(code)
    log_tool.info("run_python: running %d lines", len(code.splitlines()))
    result = run_process([sys.executable, script.name])  # same Python as this agent
    log_tool.info("run_python: %s", result.splitlines()[0])
    return result


@tool
def write_file(path: str, content: str) -> str:
    """Write text to a file. Relative paths are inside the workspace folder."""
    target = WORKSPACE / path  # an absolute path stays absolute
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    log_tool.info("write_file: wrote %d chars to %s", len(content), target)
    return f"Wrote {len(content)} characters to {target}"


@tool
def read_file(path: str) -> str:
    """Read a text file. Relative paths are inside the workspace folder."""
    target = WORKSPACE / path
    try:
        text = target.read_text()
    except Exception as e:
        return f"Could not read {target}: {e}"
    log_tool.info("read_file: read %d chars from %s", len(text), target)
    if len(text) > MAX_OUTPUT:
        return text[:MAX_OUTPUT] + f"\n... (trimmed, file has {len(text)} characters; use run_python to process it)"
    return text


tavily = TavilySearch(max_results=5, topic="general")


@tool
def web_search(query: str) -> str:
    """Search the web for facts, documentation or URLs you don't know."""
    log_tool.info("web_search: %r", query)
    try:
        results = tavily.invoke({"query": query}).get("results", [])
    except Exception as e:
        return f"Search failed: {e}"
    if not results:
        return f"No results for {query!r}. Try a different query."
    return "\n\n".join(f"{r['title']}\n{r['url']}\n{r['content']}" for r in results)


TOOLS = [update_plan, run_shell, run_python, write_file, read_file, web_search]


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
            log_model.info("decided to call tool %s", call["name"])
    else:
        log_model.info("decided no more tools needed -> final answer")


# ---------------------------------------------------------------- executor agent

EXECUTOR_PROMPT = f"""You are an executor agent. You carry out a plan step by step using tools.
The working folder is {WORKSPACE}.

Rules:
1. Work through the plan steps IN ORDER. Before a step call update_plan(n, "in_progress"),
   after it call update_plan(n, "done").
2. Use run_python for data parsing and maths. Never do maths in your head.
3. Read every tool result. If something fails (non-zero exit code, error, empty output),
   find the cause, fix it and try again. After 3 failed tries mark the step "failed"
   and move on.
4. When all steps are finished, give a short final answer to the user's task
   with the key results and the paths of any files you created."""

executor = create_agent(
    model=llm(),
    tools=TOOLS,
    system_prompt=EXECUTOR_PROMPT,
    middleware=[log_reason, log_decision],
)


def save_graph() -> None:
    """Save the executor's LangGraph architecture as an image."""
    graph = executor.get_graph()
    try:
        # Renders via the mermaid.ink web service (sends only the graph structure).
        graph.draw_mermaid_png(output_file_path=str(GRAPH_FILE))
        log_agent.info("graph saved to %s", GRAPH_FILE.name)
    except Exception as e:
        GRAPH_FILE.with_suffix(".mmd").write_text(graph.draw_mermaid())
        log_agent.warning("PNG render failed (%s); saved Mermaid source instead", e)


save_graph()


# ---------------------------------------------------------------- main loop


def run_task(task: str) -> None:
    # 1. PLAN: make a plan and let the human approve or change it.
    make_plan(task)
    while True:
        show_plan()
        feedback = ask_human("Enter to run the plan, or type changes ('skip' to cancel)")
        if not feedback:
            break
        if feedback.lower() == "skip":
            return
        make_plan(task, feedback)

    # 2. EXECUTE: the agent works through the approved plan.
    steps = "\n".join(f"{i}. {item['step']}" for i, item in enumerate(PLAN, start=1))
    message = f"Task: {task}\n\nPlan:\n{steps}"
    log_agent.info("executing %d steps (limit %d loops)", len(PLAN), STEP_LIMIT)
    result = executor.invoke({"messages": [HumanMessage(message)]}, {"recursion_limit": STEP_LIMIT})

    # 3. REPORT
    show_plan()
    show_ai(result["messages"][-1].text.strip())


def main() -> None:
    print(f"{BOLD}Planner agent on {MODEL}.{RESET} Tools: {', '.join(t.name for t in TOOLS)}.")
    print(f"Workspace: {WORKSPACE}")
    print("Describe a task. Type 'exit' to quit.")
    while True:
        try:
            task = ask_human()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not task:
            continue
        if task.lower() in {"exit", "quit"}:
            break
        try:
            run_task(task)
        except KeyboardInterrupt:
            print(f"\n{RED}Task stopped.{RESET}")
        except Exception as e:
            log_agent.error("agent error: %s", e)


if __name__ == "__main__":
    main()
