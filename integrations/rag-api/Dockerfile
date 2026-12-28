# RAG API image for ACAS.
# Built from the upstream LibreChat RAG API base image with our overlay patch.
# The overlay adds: cross-encoder reranking in /query and /query_multiple,
# empty-ingestion guard, and store-error-receipt fix.
#
# Base: registry.librechat.ai/librechat-ai/librechat-rag-api-dev-lite
#       @sha256:c9d23bc3ae380676d6c502e4a8357b55b6fb10f17d580c165084982e68f5d040
#
# Build (from the repository root):
#   docker build -t acas-rag-api:latest integrations/rag-api/
#
# Or let docker compose build it automatically:
#   docker compose -f docker-compose.yml -f compose.acas.yaml \
#     -f integrations/compose.bge-reranker.yaml up -d --build

FROM registry.librechat.ai/librechat-ai/librechat-rag-api-dev-lite@sha256:c9d23bc3ae380676d6c502e4a8357b55b6fb10f17d580c165084982e68f5d040

# Source overlay: reranker integration + ingestion fixes.
# See overlay/app/routes/document_routes.py for the full diff.
COPY overlay/app/routes/document_routes.py /app/app/routes/document_routes.py
