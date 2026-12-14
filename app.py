"""FastAPI service: POST /ask returns a grounded answer with citations.

Run:  uvicorn app:app --port 8000      then open http://localhost:8000/docs
"""
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import config
from rag.generate import NOT_FOUND, LLMError, generate
from rag.retrieve import Retriever

app = FastAPI(title="DocQA RAG")
retriever = Retriever()          # loads the index once at startup


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(config.TOP_K, ge=1, le=10)
    mode: str | None = Field(None, pattern="^(rerank|hybrid|vector|bm25)$")


class Citation(BaseModel):
    ref: int
    source: str
    page: int
    snippet: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    latency_s: float


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(retriever.chunks), "llm": config.LLM_MODEL}


@app.get("/")
def home():
    return {"message": "DocQA-RAG is running. Open /docs to try POST /ask."}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    start = time.time()
    chunks = retriever.search(req.question, k=req.top_k, mode=req.mode)
    try:
        answer = generate(req.question, chunks)
    except LLMError as e:
        raise HTTPException(status_code=503, detail=str(e))

    citations = [] if answer.startswith(NOT_FOUND) else [
        Citation(ref=i, source=c["source"], page=c["page"], snippet=c["text"][:200])
        for i, c in enumerate(chunks, start=1) if f"[{i}]" in answer
    ]
    return AskResponse(answer=answer, citations=citations, latency_s=round(time.time() - start, 2))
