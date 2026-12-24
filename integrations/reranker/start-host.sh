#!/bin/bash
# Start cross-encoder reranker service on host (using packrank venv)
# Exposes /rerank API on port 8001
cd /home/thaman/ACAS/integrations/reranker
exec /home/thaman/proj8dec/packrank/myenv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8001
