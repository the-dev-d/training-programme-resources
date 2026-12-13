"""Simple RAG (Retrieval-Augmented Generation) with Chroma DB and an agent.

Two modes, picked from a menu when you run it:

    1. Prepare knowledge   file/folder -> load -> split into chunks -> embed -> save in Chroma
    2. Chat                question -> agent searches Chroma -> quotes the chunks -> answers

The flow in chat mode:

    You ▶ question
      └─▶ agent (LLM) decides to call search_knowledge("...")
            └─▶ Chroma returns the most similar chunks
            └─▶ each chunk is widened with its 2 neighbours on each side
      └─▶ agent quotes the relevant parts, then answers from those quotes only

Prompt best practices used here (see build_context and SYSTEM_PROMPT):
    * Long documents go at the TOP, the question goes at the END.
    * Each document is wrapped in <document>, with <source> and <document_content> tags.
    * The model quotes the relevant parts first, then answers (grounding).

No memory: every question is answered on its own, with no chat history.

Usage:
    ollama pull nomic-embed-text       # embedding model (turns text into vectors)
    uv run rag.py                      # qwen3.5:4b
    uv run rag.py qwen3.5:9b           # smarter, slower
"""

import logging
import re
import sys
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_TOKEN from .env

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import ToolRuntime, tool
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:4b"
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.5-flash-lite"
EMBED_MODEL = "nomic-embed-text"
DB_DIR = Path(__file__).parent / "chroma_db"  # Chroma saves its data here
COLLECTION = "knowledge"
SUPPORTED = {".txt", ".md", ".pdf"}

CHUNK_SIZE = 1000    # characters per chunk
CHUNK_OVERLAP = 150  # shared characters between neighbours, so a sentence isn't cut in half
TOP_K = 4            # how many chunks one search returns
NEIGHBOURS = 2       # also fetch this many chunks before and after each match

# ---------------------------------------------------------------- logging & display
# Logs are dim; Human / AI messages are bold and coloured so they stand out.
DIM, BOLD, GREEN, CYAN, YELLOW, RESET = "\033[2m", "\033[1m", "\033[32m", "\033[36m", "\033[33m", "\033[0m"

logging.basicConfig(
    level=logging.INFO,
    format=f"{DIM}%(asctime)s  [%(name)s]  %(message)s{RESET}",
    datefmt="%H:%M:%S",
)
for noisy in ("httpx", "urllib3", "chromadb", "pypdf"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log_prepare = logging.getLogger("prepare")
log_tool = logging.getLogger("tool")
log_agent = logging.getLogger("agent")


def ask_human(prompt: str = "You") -> str:
    return input(f"\n{BOLD}{GREEN}{prompt} ▶{RESET} ").strip()


def show_ai(text: str) -> None:
    print(f"\n{BOLD}{CYAN}AI ▶{RESET} {text}")


# ---------------------------------------------------------------- vector store

# The same embedding model must be used to save and to search,
# otherwise the vectors live in different "spaces" and can't be compared.
vector_store = Chroma(
    collection_name=COLLECTION,
    embedding_function=OllamaEmbeddings(model=EMBED_MODEL),
    persist_directory=str(DB_DIR),
)


def chunk_count() -> int:
    return vector_store._collection.count()


# ---------------------------------------------------------------- 1. prepare knowledge


def load_file(path: Path) -> list[Document]:
    """Read one file into Documents. A PDF gives one Document per page."""
    if path.suffix.lower() == ".pdf":
        pages = PdfReader(path).pages
        return [
            Document(page.extract_text() or "", metadata={"source": path.name, "page": number})
            for number, page in enumerate(pages, start=1)
        ]
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [Document(text, metadata={"source": path.name})]


def prepare_knowledge() -> None:
    raw_path = ask_human("Document path (file or folder)").strip("'\"")
    path = Path(raw_path).expanduser()
    if not path.exists():
        print(f"{YELLOW}Not found: {path}{RESET}")
        return

    # step 1: find files
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    files = [f for f in files if f.suffix.lower() in SUPPORTED]
    if not files:
        print(f"{YELLOW}No {', '.join(sorted(SUPPORTED))} files found in {path}{RESET}")
        return
    log_prepare.info("step 1/3: found %d file(s): %s", len(files), [f.name for f in files])

    # step 2: load and split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks: list[Document] = []
    ids: list[str] = []
    for file in files:
        pages = load_file(file)
        file_chunks = splitter.split_documents(pages)
        for number, chunk in enumerate(file_chunks):
            chunks.append(chunk)
            # A fixed id per chunk means re-running on the same file
            # overwrites the old chunks instead of adding duplicates.
            ids.append(f"{file.resolve()}#{number}")
        log_prepare.info("step 2/3: %s -> %d chunk(s)", file.name, len(file_chunks))

    # step 3: embed each chunk and save it in Chroma
    log_prepare.info("step 3/3: embedding %d chunk(s) with %s and saving to Chroma", len(chunks), EMBED_MODEL)
    vector_store.add_documents(chunks, ids=ids)
    print(f"\nDone. The knowledge base now has {chunk_count()} chunk(s) in {DB_DIR.name}/")


# ---------------------------------------------------------------- 2. chat


def build_context(docs: list[Document], question: str) -> str:
    """Lay out the search results for the model, following prompt best practices:
    long documents first, wrapped in XML tags, then the instructions and the
    question at the very end."""
    blocks = []
    for index, doc in enumerate(docs, start=1):
        source = doc.metadata["source"]
        if "page" in doc.metadata:
            source += f", page {doc.metadata['page']}"
        blocks.append(
            f'<document index="{index}">\n'
            f"<source>{source}</source>\n"
            f"<document_content>\n{doc.page_content}\n</document_content>\n"
            f"</document>"
        )
    documents = "<documents>\n" + "\n".join(blocks) + "\n</documents>"

    return f"""{documents}

Using only the documents above:
1. Copy the sentences that help answer the question, word for word, into <quotes> tags.
   Put the source after each quote, like [file.pdf, page 2].
2. Answer the question inside <answer> tags, using only those quotes.

<question>{question}</question>"""


def fetch_passage(file: str, numbers: list[int]) -> Document:
    """Fetch consecutive chunks of one file from Chroma and glue them into one passage."""
    chunks = vector_store.get_by_ids([f"{file}#{n}" for n in numbers])
    chunks.sort(key=lambda c: int(c.id.rsplit("#", 1)[1]))  # Chroma may return them in any order
    text = "\n".join(c.page_content for c in chunks)

    metadata = dict(chunks[0].metadata)
    pages = sorted({c.metadata["page"] for c in chunks if "page" in c.metadata})
    if len(pages) > 1:
        metadata["page"] = f"{pages[0]}-{pages[-1]}"  # the passage spans several pages
    return Document(text, metadata=metadata)


def add_neighbours(matches: list[Document]) -> list[Document]:
    """Turn each matching chunk into a passage: the match plus NEIGHBOURS chunks on each side.

    Chunk ids look like "/path/file.pdf#12" (see prepare_knowledge), so the
    neighbours of chunk 12 are simply #10, #11, #13 and #14.
    Matches that sit close together are merged, so no text is repeated."""
    # step 1: collect the chunk numbers we want, per file
    wanted: dict[str, set[int]] = {}
    for match in matches:
        file, number = match.id.rsplit("#", 1)
        number = int(number)
        start = max(0, number - NEIGHBOURS)
        wanted.setdefault(file, set()).update(range(start, number + NEIGHBOURS + 1))

    # step 2: split the numbers into runs of consecutive chunks, one passage per run
    passages = []
    for file, numbers in wanted.items():
        run: list[int] = []
        for n in sorted(numbers):
            if run and n != run[-1] + 1:  # a gap -> the previous passage is complete
                passages.append(fetch_passage(file, run))
                run = []
            run.append(n)
        passages.append(fetch_passage(file, run))
    return passages


@tool
def search_knowledge(query: str, runtime: ToolRuntime) -> str:
    """Search the knowledge base for passages related to the query.
    Use short keyword-style queries. Call it again with a different query
    if the first results don't contain the answer."""
    log_tool.info("search_knowledge: searching Chroma for %r", query)
    docs = vector_store.similarity_search(query, k=TOP_K)
    if not docs:
        return "Nothing found in the knowledge base."
    log_tool.info("search_knowledge: matched chunks %s", [d.id.rsplit("#", 1)[1] for d in docs])

    docs = add_neighbours(docs)
    log_tool.info("search_knowledge: expanded to %d passage(s) with %d neighbour(s) each side", len(docs), NEIGHBOURS)

    # The user's original question is the first message (there is no chat history).
    question = runtime.state["messages"][0].text
    return build_context(docs, question)


SYSTEM_PROMPT = """You are a helpful assistant that answers questions using a private knowledge base.

<rules>
- Always call search_knowledge before answering. Never answer from your own general knowledge.
- If the documents do not contain the answer, say "I couldn't find that in the documents." and stop.
- Do not invent facts, numbers or sources.
</rules>

<output_format>
<quotes>
"exact sentence copied from a document" [source]
</quotes>
<answer>
A short, clear answer based only on the quotes.
</answer>
</output_format>"""


def show_reply(text: str) -> None:
    """Print the quotes dimmed (the evidence) and the answer in bold."""
    # Small models sometimes repeat <quotes> or forget a closing tag, so be forgiving.
    quotes = re.findall(r"<quotes>(.*?)</quotes>", text, re.DOTALL)
    answer = re.search(r"<answer>(.*?)(?:</answer>|$)", text, re.DOTALL)
    if quotes:
        print(f"\n{DIM}Quotes used:\n" + "\n".join(q.strip() for q in quotes) + RESET)
    show_ai(answer.group(1).strip() if answer else text.strip())


def chat() -> None:
    if chunk_count() == 0:
        print(f"{YELLOW}The knowledge base is empty. Run 'Prepare knowledge' first.{RESET}")
        return

    agent = create_agent(
        # model=ChatOllama(model=MODEL, reasoning=False),  # no thinking step, faster on CPU
        model=ChatGoogleGenerativeAI(model=MODEL, api_key=os.environ["GEMINI_TOKEN"]),
        tools=[search_knowledge],
        system_prompt=SYSTEM_PROMPT,
    )
    print(f"\nChatting with {chunk_count()} chunk(s) on {MODEL}. Type 'exit' to quit.")

    while True:
        question = ask_human()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        try:
            # A fresh message list every time = no memory between questions.
            result = agent.invoke({"messages": [HumanMessage(question)]}, {"recursion_limit": 10})
            show_reply(result["messages"][-1].text)
        except Exception as e:
            log_agent.error("agent error: %s", e)


# ---------------------------------------------------------------- menu


def main() -> None:
    print(f"{BOLD}Simple RAG with Chroma{RESET}")
    print("  1. Prepare knowledge  (add documents to the database)")
    print("  2. Chat               (ask questions about your documents)")
    try:
        choice = ask_human("Choose 1 or 2")
        if choice == "1":
            prepare_knowledge()
        elif choice == "2":
            chat()
        else:
            print("Please choose 1 or 2.")
    except (EOFError, KeyboardInterrupt):
        print()


if __name__ == "__main__":
    main()
