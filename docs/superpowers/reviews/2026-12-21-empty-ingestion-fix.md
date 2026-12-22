# Assignment F — Empty-Ingestion Fix Report (2026-12-21)

**Status: F accepted; exact candidate DEPLOYED via G and rollout coordinator-accepted.** [Current deployment report](2026-12-21-empty-ingestion-rollout.md). Evidence below records F's source/candidate work and pre-deployment state, not current runtime. No live config/data/image changes were made in F itself; G performed the authorized rollout. Pipeline optimization remains the user's work.

## Root cause (empirical, read-only probe on the pinned image)

A no-text document (blank PDF) loads as one raw Document with `page_content=""`;
the splitter drops empty content, so preparation returns `[]`.
`store_data_in_vector_db` (`app/routes/document_routes.py:992`) still returned the
truthy success dict `{"message": "Documents added successfully", "ids": []}`, and
all three ingestion routes treat any truthy dict as success — `/embed` answered
HTTP 200 `status: true`. The app (`crud.js uploadVectors`) then recorded
`embedded: true` with zero vector rows (Assignment E counterexample, file_id
`51360262-d54a-44fb-9c88-5e088e9232de`).

**Before:** blank PDF → HTTP 200 `status: true`, `ids: []` → app records
`embedded: true`, zero vectors (false ready).
**After:** blank PDF / whitespace-only input → warning log "Ingestion rejected: no
extractable text" → HTTP 5xx via the route's existing failure branch → app upload
fails, provisional-upload cleanup runs; no File record, no vectors, no embedding
calls. Unknown file types keep the existing `known_type: false` receipt.

## Fix (one file, shared boundary; no app-side change needed)

`integrations/rag-api/overlay/app/routes/document_routes.py`: in
`store_data_in_vector_db`, immediately after preparation and before any
embedding/storage — if no chunks were prepared or every prepared chunk is blank,
log a warning with the ingestion context and **return `None`**. All three callers
(`/embed`, `/local/embed`, `/embed-upload`) then fail through their existing falsy
branches: no caller edits, `/embed` contract unchanged, `known_type` (decided
earlier by the loader) untouched so no-text stays distinct from an unsupported
file type. Annotation `-> bool` corrected to `-> Optional[dict]`. Valid documents
with some blank pages are unaffected (only all-blank preparation is rejected;
page metadata/order unchanged). The app's existing `withStoredUploadCleanup`
compensation handles the rest, so the service fix alone is sufficient.

## Tests (permanent, self-contained; `integrations/rag-api/tests/`, 12 tests)

Contract map in the test file docstring. Harness fakes `app.config` /
`app.utils.health` / vector store / embeddings / auth (documented in `conftest.py`);
real code exercised: routes, preparation, loader, splitter. Fixtures generated
in-test.

- **RED (unmodified pinned source): 7 failed, 5 passed** — all 7 are assertion
  failures on the false-success receipts (e.g. `assert 200 >= 500`); the 5 passing
  are positive/preservation controls. No import/environment errors.
- **GREEN (patched overlay): 12 passed.**
- Owning upstream suite (image's own `tests/`, docker-dependent `tests/integration`
  excluded, offline-safe embeddings env): **297 passed / 15 pre-existing failures**
  (unstructured spaCy-model download attempts, blocked offline), **identical
  failure set before/after the patch** (diff-verified).
- App-side cleanup contracts (pinned Node toolchain): `packages/api`
  `src/files/{rag,operations,orphan}.spec.ts` + `provision/callback.spec.ts` —
  **361/361 passed**.
- **Artifact level:** tests inside the candidate image → **12 passed**; same tests
  inside the plain pinned base (control) → **7 failed, 5 passed**.

## Mock limitations (honest)

Routes exercised through a real FastAPI HTTP layer with test-only auth middleware
(no JWT forged); store/embeddings/config are counting fakes, so "zero embedding
calls / zero writes" is asserted against fakes. The full live app HTTP boundary was
not re-run: contract 4 rests on the 5xx route proof + the app's owning cleanup
suites (361/361) + Assignment E's live observation that HTTP-500 uploads leave zero
File records. Upstream `tests/integration` (needs Docker) not run.

## IDs, license, risks

- Base `librechat-rag-api-dev-lite@sha256:c9d23bc3…` (production rag_api, unchanged);
  pre-edit source sha256 `933631d1…a8a04` (full fingerprints in private evidence).
- Candidate `acas-rag-api:empty-ingestion-fix-candidate` =
  `sha256:3b20e80e7dc996538754e30e92109f4bd19f01ecdbb16816f18392faa49f2cdb`
  (base + exactly one COPY layer; no packages installed; build context audited —
  7 files, no env/credential artifacts).
- License: MIT, Copyright (c) 2024 Danny Avila — retained in
  `integrations/rag-api/LICENSE.upstream` (from the base image).
- Risks: (1) pre-existing upstream inconsistency — `/local/embed` and
  `/embed-upload` also false-succeed on the store *error dict* (truthy); out of
  scope, documented for a future narrow change. (2) The no-text 5xx uses the
  route's existing generic failure message; the specific reason is in the RAG
  warning log. (3) The 15 upstream failures are environmental, identical pre/post.

## Commands

```bash
cd /home/thaman/ACAS
IMG=registry.librechat.ai/librechat-ai/librechat-rag-api-dev-lite@sha256:c9d23bc3ae380676d6c502e4a8357b55b6fb10f17d580c165084982e68f5d040
W=/home/thaman/.cache/acas-empty-ingestion-fix/wheels
T=$PWD/integrations/rag-api/tests
O=$PWD/integrations/rag-api/overlay/app/routes/document_routes.py
# RED control (unmodified pinned source): 7 failed, 5 passed
docker run --rm --network none -v $W:/wheels:ro -v $T:/tests:ro -w /app \
  --entrypoint sh $IMG -c 'pip install --no-index --find-links=/wheels -q pytest 2>/dev/null; python -m pytest /tests -q -p no:cacheprovider'
# GREEN (patched overlay): 12 passed
docker run --rm --network none -v $W:/wheels:ro -v $T:/tests:ro \
  -v $O:/app/app/routes/document_routes.py:ro -w /app --entrypoint sh $IMG -c \
  'pip install --no-index --find-links=/wheels -q pytest 2>/dev/null; python -m pytest /tests -q -p no:cacheprovider'
# candidate build + in-artifact runs (candidate 12 passed; plain base 7 failed)
docker build -f integrations/rag-api/Dockerfile.candidate \
  -t acas-rag-api:empty-ingestion-fix-candidate integrations/rag-api
# app-side suites (pinned toolchain): 361/361
export PATH=/home/thaman/.cache/acas-toolchains/node-v24.22.3-linux-x64/bin:$PATH
(cd packages/api && npm run test:ci -- --runTestsByPath src/files/rag.spec.ts \
  src/files/operations.spec.ts src/files/orphan.spec.ts \
  src/files/provision/callback.spec.ts --maxWorkers=2 --coverage=false)
```

Private evidence (0700/0600): `/home/thaman/.cache/acas-empty-ingestion-fix/` —
worknotes, source fingerprints, RED/GREEN/artifact/upstream logs, wheels.
Integration home: `integrations/rag-api/` (overlay, tests, Dockerfile.candidate,
README.md, LICENSE.upstream).

## Coordinator review — approved for controlled rollout

- Reviewed the exact diff: one shared empty/all-blank guard plus corrected return annotation, no caller/security/dependency change. Existing falsy-result failure paths are used; pre-existing error-dict behavior on the other routes is not bundled into this fix.
- Verified candidate `sha256:3b20e80e7dc996538754e30e92109f4bd19f01ecdbb16816f18392faa49f2cdb` has exactly the base layers plus one COPY layer. Host overlay and candidate module SHA match **`91b9892a064fafafd96ced5ae60d78161f13b7f5ca30b53ed4bbd0dc7c90bc89`**.
- Fresh coordinator artifact run: **12 passed** in an isolated no-network container. Checked original control evidence (7 assertion failures/5 passes), worker app suites361/361 and identical before/after upstream failure sets (297 passed/15 baseline failures). The owning upstream suite is not entirely green; no new failure was introduced. No claim that mocks prove live application cleanup.
- **No blocking patch findings.** User's resume instruction clears the correctness rollout after this review. [Assignment G](../plans/2026-12-21-empty-ingestion-rollout.md) authorizes targeted RAG promotion, real native upload negative/positive controls, supported cleanup, preservation checks and rollback with current zero-billing settings. No pipeline optimization, model switch or broader source fixes.

The actual production app upload/cleanup proof is a G gate, not an already-passed F result. Full model-generated cited chat, legal accuracy and pipeline quality remain unverified/outside this fix. No production restart or data change occurred during coordinator review.
