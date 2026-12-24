"""BGE-M3 embedding service with Ollama-compatible API.

Exposes POST /api/embed and POST /api/embeddings so the LibreChat RAG API
can use BGE-M3 as a drop-in replacement for Ollama embeddings.
"""

import os
from contextlib import asynccontextmanager
from typing import List, Union

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from FlagEmbedding import BGEM3FlagModel

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
MAX_LENGTH = int(os.getenv("EMBEDDING_MAX_LENGTH", "1024"))

model = None


def get_model():
    global model
    if model is None:
        model = BGEM3FlagModel(MODEL_NAME, use_fp16=True, device=DEVICE)
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()  # Load at startup
    yield


app = FastAPI(lifespan=lifespan)


class EmbedRequest(BaseModel):
    model: str = ""
    input: Union[str, List[str]] = ""
    truncate: bool = True
    options: dict = {}
    keep_alive: Union[float, str, None] = None
    dimensions: Union[int, None] = None


class EmbeddingsRequest(BaseModel):
    model: str = ""
    prompt: str = ""
    options: dict = {}
    keep_alive: Union[float, str, None] = None


@app.get("/")
async def health():
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE}


@app.post("/api/embed")
async def embed(request: EmbedRequest):
    """Ollama-compatible batch embedding endpoint."""
    m = get_model()
    texts = [request.input] if isinstance(request.input, str) else request.input
    try:
        output = m.encode(
            texts,
            batch_size=BATCH_SIZE,
            max_length=MAX_LENGTH,
        )
        embeddings = output["dense_vecs"].tolist()
        return {"embeddings": embeddings}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/embeddings")
async def embeddings(request: EmbeddingsRequest):
    """Ollama-compatible single embedding endpoint (deprecated but still used)."""
    m = get_model()
    try:
        output = m.encode(
            [request.prompt],
            batch_size=1,
            max_length=MAX_LENGTH,
        )
        embedding = output["dense_vecs"][0].tolist()
        return {"embedding": embedding}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
