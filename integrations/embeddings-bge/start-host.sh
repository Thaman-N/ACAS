#!/bin/bash
# Start BGE-M3 embedding service on host (using packrank venv)
# Exposes Ollama-compatible API on port 11435
cd /home/thaman/ACAS/integrations/embeddings-bge
exec /home/thaman/proj8dec/packrank/myenv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 11435
