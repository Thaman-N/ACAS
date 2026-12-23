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
  - [Ollama](https://ollama.com/) for local embeddings (zero API cost)
  - [pgvector](https://github.com/pgvector/pgvector) for vector storage
  - Your documents never leave your machine

- **Multi-Model Support**
  - Use free AI models through OpenRouter or connect your own
  - Works with local models via Ollama
  - No paid API keys required for core functionality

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
            └───────────┘ └───────────┘ └───────────┘
                    │            │
                    ▼            ▼
            ┌───────────┐ ┌───────────┐
            │ Meili-    │ │  Ollama   │
            │ search    │ │(embeddings)│
            └───────────┘ └───────────┘
```

## Quick Start

```bash
# Clone the repository
git clone https://github.com/your-username/acas.git
cd acas

# Copy and configure environment
cp .env.example .env

# Start the full stack (API, client, MongoDB, pgvector, Meilisearch,
# Gotenberg renderer, Ollama embeddings)
docker compose -f docker-compose.yml -f compose.acas.yaml \
  -f integrations/compose.render-tool.yaml up -d

# Open http://localhost:3080
```

For detailed configuration, see the [LibreChat documentation](https://www.librechat.ai/docs).

## Tech Stack

| Component | Technology | License |
|---|---|---|
| Base platform | [LibreChat](https://github.com/LibreChat-AI/LibreChat) v0.8.9 | MIT |
| Agent runtime | [LangGraph](https://github.com/langchain-ai/langgraph) | MIT |
| Document rendering | [Gotenberg](https://gotenberg.dev/) | MIT |
| Local embeddings | [Ollama](https://ollama.com/) | MIT |
| Vector storage | [pgvector](https://github.com/pgvector/pgvector) | PostgreSQL |
| Database | [MongoDB](https://www.mongodb.com/) | SSPL |
| Search | [Meilisearch](https://www.meilisearch.com/) | MIT |
| Tracked changes | Custom pure-stdlib Python engine | MIT |

## License

This project is built on [LibreChat](https://github.com/LibreChat-AI/LibreChat), which is licensed under the [MIT License](https://opensource.org/licenses/MIT). The upstream license notice is retained in the `LICENSE` file.

Individual components retain their respective licenses as noted in the tech stack table above.
