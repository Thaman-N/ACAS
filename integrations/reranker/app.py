"""Cross-encoder reranker service.

Exposes POST /rerank that takes a query and list of documents,
returns reranked indices and scores.
"""

import os
from contextlib import asynccontextmanager
from typing import List, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import CrossEncoder

MODEL_NAME = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = None


def get_model():
    global model
    if model is None:
        model = CrossEncoder(MODEL_NAME, device=DEVICE)
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()
    yield


app = FastAPI(lifespan=lifespan)


class RerankRequest(BaseModel):
    query: str
    documents: List[str]
    top_k: Optional[int] = None


class RerankResponse(BaseModel):
    indices: List[int]
    scores: List[float]


@app.get("/")
async def health():
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE}


@app.post("/rerank", response_model=RerankResponse)
async def rerank(request: RerankRequest):
    m = get_model()
    if not request.documents:
        return RerankResponse(indices=[], scores=[])
    try:
        pairs = [[request.query, doc] for doc in request.documents]
        scores = m.predict(pairs)
        # Sort by score descending
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        if request.top_k:
            indexed = indexed[: request.top_k]
        indices = [int(i) for i, _ in indexed]
        sorted_scores = [float(s) for _, s in indexed]
        return RerankResponse(indices=indices, scores=sorted_scores)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
