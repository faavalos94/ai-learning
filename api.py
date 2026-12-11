import os
import secrets

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from agent import run_agent
from rag import load_chunks
from rag_embed import embed_chunks

load_dotenv()
APP_API_KEY = os.environ["APP_API_KEY"]

chunks = load_chunks("handbook.txt")
embed_chunks(chunks)

app = FastAPI(title="Acme Labs HR Agent")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class Answer(BaseModel):
    answer: str
    tool_calls: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question, x_api_key: str = Header(default="")) -> Answer:
    if not secrets.compare_digest(x_api_key, APP_API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")

    messages = [{"role": "user", "content": body.question}]
    answer, tool_calls = run_agent(messages, chunks)
    return Answer(answer=answer, tool_calls=tool_calls)
