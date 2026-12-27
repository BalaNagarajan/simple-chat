"""Minimal client: build a prompt with LangChain, send it to Ollama over raw HTTP."""

import requests
from langchain_core.prompts import ChatPromptTemplate

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "mistral"

# Prompt template: a system role for the movie expert + the user's question.
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a friendly movie expert. Answer questions about movies."),
        ("human", "{question}"),
    ]
)

# LangChain message types -> Ollama API roles
ROLE_MAP = {"system": "system", "human": "user", "ai": "assistant"}


def ask_movie_bot(question: str) -> str:
    # 1. Fill the template with the user's question
    messages = prompt.format_messages(question=question)

    # 2. Convert to the JSON shape Ollama expects
    payload = {
        "model": MODEL,
        "messages": [{"role": ROLE_MAP[m.type], "content": m.content} for m in messages],
        "stream": False,  # return the whole answer at once
    }

    # 3. Raw HTTP call to the local Ollama server
    response = requests.post(OLLAMA_URL, json=payload)

    # 4. Pull the answer text out of the JSON response
    return response.json()["message"]["content"]


if __name__ == "__main__":
    print(ask_movie_bot("Recommend one classic sci-fi movie in two sentences."))
