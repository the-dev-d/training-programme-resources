"""LLM quiz generator: the LLM writes the questions, plain Python runs the quiz.

    you pick a topic and a difficulty (1-10)
      -> LLM (one call, quiz master persona)  writes all 6 questions as JSON
      -> PROGRAM                              asks each question, checks your
                                              answer, keeps the score

The LLM is only used once. After that, checking answers and counting the
score is normal Python code: no more LLM calls.

Keys go in .env (the shared one in the parent folder works):
    GEMINI_TOKEN=...      https://aistudio.google.com/apikey

Usage:
    uv run quiz.py                       # gemini-3.5-flash-lite
    uv run quiz.py gemini-3.8-flash      # pick another model
"""

import json
import os
import sys

from dotenv import load_dotenv

load_dotenv()  # reads GEMINI_TOKEN from .env

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemini-3.5-flash-lite"
NUM_QUESTIONS = 4

if not os.environ.get("GEMINI_TOKEN"):
    sys.exit("GEMINI_TOKEN is not set. Add it to .env (see the top of this file).")


# ---------------------------------------------------------------- question JSON structure
# This is the shape every question must have. The LLM is forced to reply
# with JSON that matches it, so we never have to parse free text.
#
#   {
#     "question": "What is the capital of France?",
#     "options": ["Berlin", "Paris", "Rome", "Madrid"],
#     "correct_answer": 2          <- option number, 1 to 4
#   }
class Question(BaseModel):
    question: str = Field(description="The quiz question")
    options: list[str] = Field(description="Exactly 4 answer options")
    correct_answer: int = Field(description="Number of the correct option, 1 to 4")


class Quiz(BaseModel):
    questions: list[Question] = Field(description=f"Exactly {NUM_QUESTIONS} questions")


# ---------------------------------------------------------------- 1. ask for topic & difficulty
topic = input("Quiz topic: ").strip()

difficulty = 0
while difficulty < 1 or difficulty > 10:
    text = input("Difficulty (1 = easy, 10 = very hard): ").strip()
    if text.isdigit():
        difficulty = int(text)

# ---------------------------------------------------------------- 2. LLM writes all questions at once
persona = f"""You are a quiz master. You write multiple choice quizzes.
Your difficulty level is {difficulty} out of 10.
  1-3  : easy, basic facts anyone learning the topic would know
  4-6  : medium, needs a solid understanding of the topic
  7-8  : hard, detailed knowledge, tricky but fair options
  9-10 : expert, obscure details, all options look plausible
Each question has exactly 4 options and only one correct answer.
Vary the position of the correct answer."""

request = f"Write {NUM_QUESTIONS} questions about: {topic}"

print(f"\nThe quiz master is preparing {NUM_QUESTIONS} questions...\n")

llm = ChatGoogleGenerativeAI(model=MODEL, api_key=os.environ["GEMINI_TOKEN"])
quiz_master = llm.with_structured_output(Quiz)
quiz = quiz_master.invoke([("system", persona), ("human", request)])

# ---------------------------------------------------------------- 3. the program runs the quiz
score = 0

# Save the questions to a file. quiz is a Pydantic object, not a dict,
# so json.dumps can't handle it directly: model_dump() turns it into a dict first.
with open("quiz-generated.json", "w") as questions:
    questions.write(json.dumps(quiz.model_dump(), indent=2))

for number, q in enumerate(quiz.questions[:NUM_QUESTIONS], start=1):
    print(f"Question {number}: {q.question}")
    for option_number, option in enumerate(q.options, start=1):
        print(f"   {option_number}. {option}")

    answer = 0
    while answer < 1 or answer > 4:
        text = input("Your answer (1-4): ").strip()
        if text.isdigit():
            answer = int(text)

    if answer == q.correct_answer:
        score += 1
        print("Correct!\n")
    else:
        print(f"Wrong. The answer was {q.correct_answer}. {q.options[q.correct_answer - 1]}\n")

print(f"Final score: {score} / {NUM_QUESTIONS}")
