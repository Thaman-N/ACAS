<p align="center">
  <h1 align="center">ACAS</h1>
  <p align="center">
    <strong>Open-source legal document intelligence</strong>
  </p>
</p>

---

ACAS is a self-hosted legal-document assistant that adds document-native AI capabilities on top of LibreChat. It combines retrieval-augmented generation with inline citations, native Office document rendering, tracked-changes review, and a skill-based agent system — all running locally with zero API costs.

## Features

- **Native Document Rendering**
  - DOCX and PPTX files render to PDF in the preview dialog via [Gotenberg](https://gotenberg.dev/)
  - Click any citation to see the exact source passage in context
  - PDF preview with page-level navigation

- **Inline Citations with Source Linking**
  - Every claim in a response links to its source document and page
  - Hover cards show the cited passage, file name, and page number
  - Citations persist across conversation turns
  - Multiple searches in one answer each get their own distinct citations

- **Tracked Changes Review**
  - Accept or reject individual DOCX tracked changes from the UI
  - Per-change and bulk accept/reject controls
  - Resolved documents save as new files — originals stay untouched
  - No Microsoft Word required — works entirely in the browser

- **Skill-Based Agent System**
  - Pre-built assistants for common document tasks
  - Word documents: create, edit, and review
  - PowerPoint: generate and extract presentations
  - Runs Python code in a secure sandbox for complex document work

- **Tool Approval Controls**
  - First-tool-call gate: review and approve before the agent executes any tool
  - Per-run approval with a single click — subsequent tools auto-approve
  - Header toggle to bypass all approval prompts when needed

- **Project Organization**
  - Group conversations into projects with shared instructions and files
  - Tag-based folding for conversations within projects
  - Cross-project cited Q&A across uploaded document collections

- **Persistent Memory**
  - User preferences (drafting style, jurisdiction, citation format) persist across sessions
  - Automatic memory extraction after conversations
  - Managed via the Memories side panel

- **Scheduled Agent Runs**
  - Create recurring or one-off background agent tasks
  - Run now or on a schedule

- **Local RAG Pipeline**
  - Upload documents and search across them with AI
  - [BGE-M3](https://huggingface.co/BAAI/bge-m3) dense embeddings (1024-dim, multilingual)
  - Cross-encoder reranker (MS-MARCO MiniLM) for result refinement
  - [pgvector](https://github.com/pgvector/pgvector) for vector storage
  - Your documents never leave your machine

- **Multi-Model Support**
  - Use free AI models through OpenRouter or connect your own
  - Works with local models via Ollama
  - No paid API keys required for core functionality

## Retrieval Benchmarks

Evaluated on legal-domain retrieval benchmarks. All models run locally on consumer GPU.

### LegalBench-RAG (span-level recall@10, fixed 1800-char chunks)

| Benchmark | BM25 | Dense (BGE-M3) | Dense + CE Reranker |
|---|---|---|---|
| Privacy QA | 0.480 | 0.868 | **0.875** |
| ContractNLI | 0.385 | **0.455** | 0.416 |
| CUAD | 0.409 | 0.564 | **0.638** |

### ACORD (legal clause retrieval, nDCG@5)

| Pipeline | nDCG@5 | nDCG@10 | 3-star P@5 | 4-star P@5 |
|---|---|---|---|---|
| BM25 (published baseline) | 52.5 | 54.0 | 50.9 | 38.9 |
| BM25 + CE-MiniLM (published) | 59.3 | 60.9 | 60.0 | 43.5 |
| **BGE-M3 dense (ours)** | **56.4** | **56.9** | **50.9** | 37.1 |
| **BGE-M3 + CE reranker (ours)** | **60.6** | **62.1** | **59.4** | **45.1** |

Our BGE-M3 + cross-encoder pipeline outperforms the published BM25 baseline and matches
the published BM25 + cross-encoder results, using fully local models with zero API costs.

## Uploading Documents

LibreChat has two upload modes, and the right one depends on what you need:

| Mode | How | What happens | Best for |
|---|---|---|---|
| **File Search (RAG)** | Attach menu → **Upload for File Search** | File is chunked, embedded with BGE-M3, stored in pgvector. Agent retrieves relevant passages via `file_search` tool with inline citations. | Large documents, cited answers, multi-document Q&A |
| **Message attachment** | Attach menu → default upload (in a non-agent chat) | Full text is loaded into the LLM context window. Agent reads the entire document inline. | Small documents, quick one-off questions |

**Important:** In an agent conversation, the default upload may not attach the file to the
message context. Always use **Upload for File Search** when you want the agent to retrieve
and cite from the document. Files uploaded this way persist in the agent's knowledge base
across conversations.

The agent must have the `file_search` tool enabled for RAG to work. The included
"ACAS Documents" agent has it pre-configured.

## Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   React Client  │────▶│   LibreChat API  │────▶│  LangGraph      │
│   (Frontend)    │◀────│   (Node.js)      │◀────│  Agent Runtime  │
└─────────────────┘     └────────┬─────────┘     └─────────────────┘
                                 │
                    ┌────────────┼────────────┐
                    ▼            ▼            ▼
            ┌───────────┐ ┌───────────┐ ┌───────────┐
            │  MongoDB  │ │ pgvector  │ │ Gotenberg │
            │ (chats,   │ │ (vectors) │ │ (DOCX→PDF)│
            │  files)   │ │           │ │           │
            └───────────┘ └─────┬─────┘ └───────────┘
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
            ┌───────────────┐       ┌───────────────┐
            │   BGE-M3      │       │ Cross-Encoder │
            │  Embeddings   │       │   Reranker    │
            │  (port 11435) │       │  (port 8001)  │
            └───────────────┘       └───────────────┘
                    │                       │
                    └───────────┬───────────┘
                                ▼
                        ┌───────────────┐
                        │   RAG API     │
                        │  (FastAPI)    │
                        │ embed → search│
                        │   → rerank    │
                        └───────────────┘
```

## Quick Start

```bash
# Clone the repository
git clone https://github.com/Thaman-N/ACAS.git
cd ACAS

# Copy and configure environment
cp .env.example .env

# Start the full stack (API, client, MongoDB, pgvector, Meilisearch,
# Gotenberg renderer, BGE-M3 embeddings, cross-encoder reranker)
docker compose -f docker-compose.yml -f compose.acas.yaml \
  -f integrations/compose.render-tool.yaml \
  -f integrations/compose.bge-reranker.yaml up -d --build

# Open http://localhost:3080
```

For detailed configuration, see the [LibreChat documentation](https://www.librechat.ai/docs).

### GPU Acceleration (Optional)

Docker runs on CPU by default. Host-based services use GPU automatically.

To enable GPU for Docker: install [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html), run `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`, then uncomment the `deploy.resources` section in `integrations/compose.bge-reranker.yaml`.

### Local Development (Host-Based Services)

If you have a Python environment with ML dependencies already installed:

```bash
# Start embedding and reranker services directly on host
./integrations/embeddings-bge/start-host.sh &
./integrations/reranker/start-host.sh &

# Use the host-based compose overlay
 docker compose -f docker-compose.yml -f compose.acas.yaml \
  -f integrations/compose.render-tool.yaml \
  -f integrations/compose.bge-reranker-host.yaml up -d
```

## Tech Stack

| Component | Technology | License |
|---|---|---|
| Base platform | [LibreChat](https://github.com/LibreChat-AI/LibreChat) v0.8.9 | MIT |
| Agent runtime | [LangGraph](https://github.com/langchain-ai/langgraph) | MIT |
| Document rendering | [Gotenberg](https://gotenberg.dev/) | MIT |
| Dense embeddings | [BGE-M3](https://huggingface.co/BAAI/bge-m3) | MIT |
| Reranker | [MS-MARCO MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | Apache 2.0 |
| Vector storage | [pgvector](https://github.com/pgvector/pgvector) | PostgreSQL |
| Database | [MongoDB](https://www.mongodb.com/) | SSPL |
| Search | [Meilisearch](https://www.meilisearch.com/) | MIT |
| Tracked changes | Custom pure-stdlib Python engine | MIT |

## License

This project is built on [LibreChat](https://github.com/LibreChat-AI/LibreChat), which is licensed under the [MIT License](https://opensource.org/licenses/MIT). The upstream license notice is retained in the `LICENSE` file.

Individual components retain their respective licenses as noted in the tech stack table above.
