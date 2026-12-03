"""Send one message to Anthropic Claude using Anthropic's own SDK (anthropic).

Usage:
    uv run chat_claude.py
"""

import os

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY from .env

# 1. Create the client
client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

user_input = input("You ▶ ")

# 2. Send the message
#    - method is  client.messages.create(...)
#    - the system prompt is its own top-level `system` argument
#    - max_tokens is REQUIRED here (the other two SDKs don't need it)
response = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=16000,
    system="You are a helpful assistant.",
    messages=[
        {"role": "user", "content": user_input},
    ],
)

# 3. Read the reply  ->  response.content is a LIST of blocks
#    (thinking, text, tool calls...), so we pick out the text ones.
reply = "".join(block.text for block in response.content if block.type == "text")
print("Claude ▶", reply)
