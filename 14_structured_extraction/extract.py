"""Structured output from unstructured text: entities and relationships.

    input.txt   a plain paragraph (unstructured text)
      -> LLM    one call, forced to reply in our JSON structure
      -> output.txt   entities + relationships as JSON (structured data)

This is the first step of building a knowledge graph: the entities become
the nodes and the relationships become the edges.

Keys go in .env (the shared one in the parent folder works):
    GEMINI_TOKEN=...      https://aistudio.google.com/apikey

Usage:
    uv run extract.py                       # gemini-3.5-flash-lite
    uv run extract.py gemini-3.8-flash      # pick another model
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_TOKEN from .env

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.5-flash-lite"
HERE = Path(__file__).parent
INPUT_FILE = HERE / "input.txt"
OUTPUT_FILE = HERE / "output.txt"

if not os.environ.get("GEMINI_TOKEN"):
    sys.exit("GEMINI_TOKEN is not set. Add it to .env (see the top of this file).")


# ---------------------------------------------------------------- the structure we want
# An entity is a "thing" in the text: a person, place, organization, object...
#   {"name": "Maria Lopez", "type": "Person"}
class Entity(BaseModel):
    name: str = Field(description="Name of the entity, as written in the text")
    type: str = Field(description="Kind of entity, e.g. Person, Place, Organization, Product")


# A relationship connects two entities:  source --relation--> target
#   {"source": "Maria Lopez", "relation": "LIVES_IN", "target": "Elmswood"}
class Relationship(BaseModel):
    source: str = Field(description="Name of the entity the relationship starts from")
    relation: str = Field(description="The relationship in UPPER_SNAKE_CASE, e.g. LIVES_IN")
    target: str = Field(description="Name of the entity the relationship points to")


class Extraction(BaseModel):
    entities: list[Entity]
    relationships: list[Relationship]


# ---------------------------------------------------------------- 1. load the text
text = INPUT_FILE.read_text()
print(f"Read {len(text)} characters from {INPUT_FILE.name}\n")

# ---------------------------------------------------------------- 2. one LLM call
instructions = """Extract all entities and the relationships between them from the text.
Only use facts that are stated in the text.
Every relationship must use entity names from your entity list."""

llm = ChatGoogleGenerativeAI(model=MODEL, api_key=os.environ["GEMINI_TOKEN"])
extractor = llm.with_structured_output(Extraction)
result = extractor.invoke([("system", instructions), ("human", text)])

# ---------------------------------------------------------------- 3. show and save the result
print("Entities:")
for entity in result.entities:
    print(f"   {entity.name}  ({entity.type})")

print("\nRelationships:")
for rel in result.relationships:
    print(f"   {rel.source} --{rel.relation}--> {rel.target}")

# result is a Pydantic object: model_dump() turns it into a dict for json.dumps
OUTPUT_FILE.write_text(json.dumps(result.model_dump(), indent=2))
print(f"\nSaved to {OUTPUT_FILE.name}")
