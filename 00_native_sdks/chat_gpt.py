"""Send one message to OpenAI GPT using OpenAI's own SDK (openai).

Usage:
    uv run chat_gpt.py
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # reads OPENAI_API_KEY from .env

# 1. Create the client
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

user_input = input("You ▶ ")

# 2. Send the message
#    - method is  client.chat.completions.create(...)
#    - the system prompt is just another message with role "system"
response = client.chat.completions.create(
    model="gpt-5-mini",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user_input},
    ],
)

# 3. Read the reply  ->  response.choices[0].message.content
print("GPT ▶", response.choices[0].message.content)
