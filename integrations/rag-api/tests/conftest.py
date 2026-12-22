"""Isolated test harness for the pinned rag-api ingestion boundary.

What is REAL (exercised): app.routes.document_routes (all three ingestion routes,
store_data_in_vector_db, _prepare_documents_sync), app.utils.document_loader
(get_loader/clean_text), app.scope, app.models, app.constants, the
async_pg_vector import chain, and the langchain text splitter.

What is FAKED (isolated, no live datastores/credentials/network):
- app.config — the real module initializes embeddings and the vector store at
  import time (needs a live database). A stub module with the pinned default
  values is installed in sys.modules BEFORE any app.* import.
- app.utils.health — imports live DB health clients; stubbed (unrelated to
  ingestion).
- vector_store object + embedding function — counting fakes that record every
  call so tests can assert "zero embedding calls and zero vector writes".
- auth — a test-only middleware sets request.state.user; no JWT is forged and
  no real credential is used.

Run inside a throwaway container from the pinned image (see README.md):
  pytest /tests -v
"""

import asyncio
import enum
import logging
import os
import sys
import tempfile
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

SOURCE_ROOT = os.environ.get("RAG_SOURCE_ROOT", "/app")
if SOURCE_ROOT not in sys.path:
    sys.path.insert(0, SOURCE_ROOT)

TEST_USER_ID = "testuser"


class VectorDBType(enum.Enum):
    PGVECTOR = "pgvector"
    ATLAS_MONGO = "atlas-mongo"


class CountingEmbeddings:
    """Dummy embedding function; records every call (texts seen)."""

    def __init__(self):
        self.calls = []

    def embed_documents(self, texts):
        texts = list(texts)
        self.calls.append(("documents", texts))
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text):
        self.calls.append(("query", [text]))
        return [0.1, 0.2, 0.3]

    def __call__(self, texts):  # langchain Embeddings interface fallback
        return self.embed_documents(texts)


class FakeVectorStore:
    """Sync-store fake: records every add_documents call and returned ids."""

    def __init__(self):
        self.add_calls = []
        self.embedding_function = CountingEmbeddings()
        self.raise_on_add = None

    def add_documents(self, docs, ids=None, **kwargs):
        docs = list(docs)
        if self.raise_on_add is not None:
            raise self.raise_on_add
        self.add_calls.append({"docs": docs, "ids": list(ids) if ids is not None else None})
        return list(ids) if ids is not None else [f"id-{i}" for i in range(len(docs))]


def _install_fake_modules(upload_dir):
    """Install stub app.config / app.utils.health before any app.* import."""
    config = types.ModuleType("app.config")
    config.logger = logging.getLogger("rag-api-test")
    config.vector_store = FakeVectorStore()
    config.VECTOR_DB_TYPE = VectorDBType.PGVECTOR
    config.VectorDBType = VectorDBType
    config.RAG_UPLOAD_DIR = str(upload_dir)
    # pinned defaults (app/config.py): CHUNK_SIZE 1500, CHUNK_OVERLAP 100,
    # PARALLEL_EXECUTION 2, EMBEDDING_MAX_QUEUE_SIZE 3, RAG_DISTANCE_THRESHOLD None
    config.CHUNK_SIZE = 1500
    config.CHUNK_OVERLAP = 100
    config.PARALLEL_EXECUTION = 2
    config.EMBEDDING_MAX_QUEUE_SIZE = 3
    config.RAG_DISTANCE_THRESHOLD = None
    # sync store path for deterministic tests; batched path is exercised by
    # monkeypatching document_routes.EMBEDDING_BATCH_SIZE in one test
    config.EMBEDDING_BATCH_SIZE = 0
    config.known_source_ext = [
        "go", "py", "java", "sh", "bat", "ps1", "cmd", "js", "ts", "css",
        "cpp", "hpp", "h", "c", "cs", "sql", "log", "ini", "pl", "pm", "r",
        "dart", "dockerfile", "env",
    ]
    config.PDF_EXTRACT_IMAGES = False
    config.DSN = "postgresql://test:test@invalid:5432/test"
    config.POSTGRES_SCHEMA = None
    config.ATLAS_MONGO_DB_URI = None
    sys.modules["app.config"] = config

    health = types.ModuleType("app.utils.health")
    health.is_health_ok = lambda *args, **kwargs: True
    sys.modules["app.utils.health"] = health
    return config


_UPLOAD_DIR = tempfile.mkdtemp(prefix="rag-api-test-uploads-")
FAKE_CONFIG = _install_fake_modules(_UPLOAD_DIR)

# Import the real route module only after the stubs are in place.
import app.routes.document_routes as document_routes  # noqa: E402


@pytest.fixture()
def store():
    """The fake vector store bound into the stubbed config."""
    store = FAKE_CONFIG.vector_store
    store.add_calls.clear()
    store.embedding_function.calls.clear()
    store.raise_on_add = None
    return store


@pytest.fixture()
def embeddings(store):
    return store.embedding_function


@pytest.fixture()
def executor():
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="rag-test")
    yield pool
    pool.shutdown(wait=True)


@pytest.fixture()
def upload_dir():
    return _UPLOAD_DIR


@pytest.fixture()
def client(executor):
    """Real FastAPI HTTP layer around the real router; test-only auth middleware
    sets request.state.user (no JWT, no credentials)."""
    from fastapi import FastAPI, Request
    from fastapi.testclient import TestClient

    app = FastAPI()

    @app.middleware("http")
    async def _test_auth(request: Request, call_next):
        request.state.user = {"id": TEST_USER_ID}
        return await call_next(request)

    app.include_router(document_routes.router)
    app.state.thread_pool = executor
    with TestClient(app) as test_client:
        yield test_client


def run(coro):
    """Run an async callable in tests without requiring pytest-asyncio."""
    return asyncio.run(coro)
