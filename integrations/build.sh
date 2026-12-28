#!/bin/bash
# Build all ACAS custom images.
# Usage: ./integrations/build.sh
set -e

cd "$(dirname "$0")/.."

echo "=== Building RAG API (with reranker overlay) ==="
docker build -t acas-rag-api:latest integrations/rag-api/

echo "=== Building BGE-M3 embedding service ==="
docker build -t acas-embeddings-bge:latest integrations/embeddings-bge/

echo "=== Building cross-encoder reranker service ==="
docker build -t acas-reranker:latest integrations/reranker/

echo "=== All images built ==="
docker images | grep acas
