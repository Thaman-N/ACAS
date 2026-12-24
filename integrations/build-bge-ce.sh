#!/bin/bash
# Build and deploy BGE-M3 + reranker stack
set -e

cd /home/thaman/ACAS

echo "=== Building BGE-M3 embedding service ==="
docker build -t acas-embeddings-bge:latest integrations/embeddings-bge/

echo "=== Building reranker service ==="
docker build -t acas-reranker:latest integrations/reranker/

echo "=== Building RAG API with reranker overlay ==="
TIMESTAMP=$(date -u +%Y%m%dT%H%M%SZ)
docker build -f integrations/rag-api/Dockerfile.candidate \
    -t acas-rag-api:bge-ce-reranker-${TIMESTAMP} \
    integrations/rag-api/

echo "=== Build complete ==="
echo "RAG API image: acas-rag-api:bge-ce-reranker-${TIMESTAMP}"
echo ""
echo "To deploy, update compose.acas.yaml rag_api image to:"
echo "  image: acas-rag-api:bge-ce-reranker-${TIMESTAMP}"
echo "Then run:"
echo "  docker compose -f docker-compose.yml -f compose.acas.yaml -f integrations/compose.bge-reranker.yaml up -d"
