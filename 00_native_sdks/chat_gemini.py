"""Send one message to Google Gemini using Google's own SDK (google-genai).

Usage:
    uv run chat_gemini.py
"""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()  # reads GEMINI_TOKEN from .env

# 1. Create the client
client = genai.Client(api_key=os.environ["GEMINI_TOKEN"])

user_input = input("You ▶ ")

# 2. Send the message
#    - method is  client.models.generate_content(...)
#    - the user text goes in `contents`
#    - the system prompt hides inside a separate config object
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=user_input,
    config=types.GenerateContentConfig(
        system_instruction="You are a helpful assistant.",
    ),
)

# 3. Read the reply  ->  response.text
print("Gemini ▶", response.text)
