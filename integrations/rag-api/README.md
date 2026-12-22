# rag-api empty-ingestion fix (Assignment F, 2026-12-21)

Narrow fix for the no-text false-ready bug found in Assignment E: a supported
document with no extractable text (e.g. a blank PDF) was acknowledged with a
success receipt (`status: true`, `ids: []`) and the application recorded it as
`embedded: true` with zero vector rows.

**Status: DEPLOYED (Assignment G, 2026-12-21).** rag_api runs this exact overlay: image `acas-rag-api:empty-ingestion-fix-20261221T183622Z` = `sha256:3b20e80e7dc996538754e30e92109f4bd19f01ecdbb16816f18392faa49f2cdb`, running source SHA `91b9892a064fafafd96ced5ae60d78161f13b7f5ca30b53ed4bbd0dc7c90bc89`. Rollout evidence: [G report](../../docs/superpowers/reviews/2026-12-21-empty-ingestion-rollout.md); fix evidence: [F report](../../docs/superpowers/reviews/2026-12-21-empty-ingestion-fix.md). No pipeline tuning or additional source fixes are included.

## Follow-up fix (2026-12-22): store-error false-success receipts

`store_data_in_vector_db` returns a truthy error dict
(`{"message": "An error occurred while adding documents.", "error": str(e)}`)
when storage fails. `/local/embed` checked only `if result:` and `/embed-upload`
checked only `if not result:`, so a storage failure was acknowledged with an
HTTP 200 `status: true` receipt. `/embed` already inspected `"error" in result`
and was not affected. Fix: the two lagging callers now reject error dicts
exactly like `/embed` (two one-line condition changes; the shared function's
contract is unchanged). Regressions: `tests/test_store_error_receipt.py`
(4 tests; RED on the unmodified pinned source: the two error tests fail with
the 200 receipt, GREEN with the overlay: 16/16 for the whole directory).

**Impact note:** every app embedding path (strategies.js handleFileUpload,
provision.js, process.js) funnels through `uploadVectors`
(api/server/services/Files/VectorDB/crud.js), which posts to `/embed` only —
the app-facing route already failed honestly. `/local/embed` and
`/embed-upload` have no callers in this repo; the bug was latent in the
service contract (any direct/future caller would have false-succeeded).

## Provenance

- Upstream base image (pre-G production; current production adds the reviewed overlay):
  `registry.librechat.ai/librechat-ai/librechat-rag-api-dev-lite@sha256:c9d23bc3ae380676d6c502e4a8357b55b6fb10f17d580c165084982e68f5d040`
- Source: `/app/app/routes/document_routes.py` extracted read-only from that image
  (pre-edit sha256 `933631d133006ee210c308ada302d3e8884357d8e1f9238c6e2d18c9f28a8a04`;
  full per-file fingerprints in the private evidence dir `SHA256SUMS-pre-edit.txt`).
- Upstream project: LibreChat-AI/rag-api (the image ships its own `tests/`,
  `pytest.ini`, `test_requirements.txt`). License: MIT, Copyright (c) 2024 Danny
  Avila — retained verbatim in `LICENSE.upstream` (copied from the image).
- The overlay file derives from the pinned source; the patch is the diff shown in
  the Assignment F report (one guard block + one annotation correction).

## Layout

- `overlay/app/routes/document_routes.py` — the only changed file (full patched copy).
- `Dockerfile.candidate` — `FROM` the pinned digest, `COPY` of the overlay file only;
  no package installation, no base change.
- `tests/` — permanent regressions (12 tests) with self-contained fixture
  generators; harness fakes `app.config`/`app.utils.health`/vector store/embeddings
  (documented in `conftest.py`); no live datastores, credentials or network.
- `LICENSE.upstream` — MIT license retained from the base image.

## Root cause (one paragraph)

`store_data_in_vector_db` prepared zero chunks for no-text input (the text splitter
drops empty content) and still returned the truthy success dict
`{"message": "Documents added successfully", "ids": []}`; all three ingestion
routes treated any truthy dict as success, so `/embed` answered HTTP 200
`status: true` and the app recorded `embedded: true` with zero vectors.

## Fix

In `store_data_in_vector_db`, immediately after preparation and before any
embedding/storage: if no chunks were prepared or every prepared chunk is blank,
log a warning with the ingestion context and return `None`. Every caller fails
through its existing falsy branch, so the `/embed` contract is unchanged and
`known_type` (decided earlier by the loader) still distinguishes no-text from an
unsupported file type. Valid documents with some blank pages are unaffected.

## Verification (all offline: `--network none`, wheels pre-fetched)

```bash
IMG=registry.librechat.ai/librechat-ai/librechat-rag-api-dev-lite@sha256:c9d23bc3ae380676d6c502e4a8357b55b6fb10f17d580c165084982e68f5d040
WHEELS=/home/thaman/.cache/acas-empty-ingestion-fix/wheels
TESTS=$PWD/integrations/rag-api/tests
OVERLAY=$PWD/integrations/rag-api/overlay/app/routes/document_routes.py

# RED control — unmodified pinned source: 7 failed, 5 passed (assertion failures)
docker run --rm --network none -v $WHEELS:/wheels:ro -v $TESTS:/tests:ro \
  -w /app --entrypoint sh $IMG -c \
  'pip install --no-index --find-links=/wheels -q pytest 2>/dev/null; python -m pytest /tests -q -p no:cacheprovider'

# GREEN — patched overlay over the pinned source: 12 passed
docker run --rm --network none -v $WHEELS:/wheels:ro -v $TESTS:/tests:ro \
  -v $OVERLAY:/app/app/routes/document_routes.py:ro \
  -w /app --entrypoint sh $IMG -c \
  'pip install --no-index --find-links=/wheels -q pytest 2>/dev/null; python -m pytest /tests -q -p no:cacheprovider'

# owning upstream suite (image's own tests/, docker-dependent integration dir
# excluded; offline-safe embeddings env): 297 passed / 15 pre-existing failures
# (unstructured spaCy model download attempts), IDENTICAL before and after patch
docker run --rm --network none \
  -e EMBEDDINGS_PROVIDER=ollama -e OLLAMA_BASE_URL=http://127.0.0.1:9 \
  -v $WHEELS:/wheels:ro -w /app --entrypoint sh $IMG -c \
  'pip install --no-index --find-links=/wheels -q pytest pytest-asyncio mongomock 2>/dev/null; python -m pytest tests --ignore=tests/integration -q -p no:cacheprovider'

# candidate artifact
docker build -f integrations/rag-api/Dockerfile.candidate \
  -t acas-rag-api:empty-ingestion-fix-candidate integrations/rag-api
# then run the same pytest commands inside the candidate image (GREEN) and inside
# the plain pinned base image (RED control) — see the Assignment F report.
```

App-side cleanup contracts (contract 4) were verified with the pinned Node toolchain:
`packages/api` suites `src/files/{rag,operations,orphan}.spec.ts` +
`src/files/provision/callback.spec.ts` — 361/361 passed.
