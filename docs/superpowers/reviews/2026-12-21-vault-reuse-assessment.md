# Vault reuse assessment — Assignment D (read-only)

Date: 2026-12-21. Assessment only: no code changed, no uploads/indexing/inference, no credential
use, no service changes. Runtime claims are from read-only source inspection of the pinned images
and aggregate metadata; nothing was executed against live models or embedders.

> **Coordinator status:** native reuse is promising, but this report is not an approved implementation design. G3's pre-delete proposal and G4's prompt-injection claim are not accepted as written. Complete the bounded [D1 corrections](../plans/2026-12-21-vault-assessment-corrections.md) before any patch, provider test or agent change.

## 1. Recommendation first

**Reuse the native chain almost end-to-end: chat Projects as the collection + the existing
`file_search` agent tool + the pinned RAG API/pgvector already deployed.** The smallest usable
slice (maps to features 3.1–3.2): *a user creates a Project, uploads ordinary text PDF/DOCX in a
project conversation with a `file_search`-enabled agent, sees honest ready/processing/failed
status, and asks collection-scoped questions that return answers citing file + page.*

What a user could do afterward: organize matter documents into a private Project, ask "what does
this collection say about assignment/consent?" and get top-k cited passages — **not** exhaustive
review (feature-triage §3 explicitly separates retrieval from collection-wide coverage).

Non-goals: folders/matter hierarchy, connectors, sharing/roles, Review Tables, OCR/scanned PDFs,
100k-document scale, custom RAG or a new vector store.

**The chain already exists in code; it stops at one unproven prerequisite: a working server-side
embedding credential.** The vector index is empty (0 rows) and no document has ever been embedded
in this deployment.

## 2. Reuse matrix

| Capability | Existing route/function | Evidence | Status |
| --- | --- | --- | --- |
| Authenticated upload + ownership | `api/server/routes/files/index.js:22` (`requireJwtAuth`); `files.js:78,106,117` | source | implemented |
| Primary bytes + identity | storage strategies; File record (`file_id` UUID, user, tenantId, bytes); code outputs carry `metadata.codeOutput.sha256` | source + Assignment C baseline hashes | implemented |
| Extraction/chunking/indexing | `api/server/services/Files/process.js:1230-1282` → `VectorDB/crud.js:38-100` POST `/embed` (JWT, raw bytes); RAG `document_routes.py:1197,338` (`load_file_content` on **full bytes** — complete extraction, not the app's truncated preview `text`) | pinned image source | implemented, **never run here** (index empty) |
| Processing status | File `embedded` flag; project availability `resources.ts:22-40`; UI `ProjectResources.tsx:61-92,291-370` (processing/failed/ready + 409 retry) | source | implemented |
| Collection | chat Projects: `chatProject` schema (`file_ids[]`, user, tenantId); `routes/projects.js` (JWT); `projects/handlers.ts:311-344` (owner+tenant → 404 foreign) | source | implemented |
| Collection → search wiring | `initialize.ts:2043-2082` (`canUseProjectFileSearch` hydrates owner/tenant-scoped project files) + `:320-382` `addProjectFilesToFileSearch` (merges into `tool_resources.file_search`; queues unembedded files for lazy re-embed) | source | implemented, gated |
| Search | `fileSearch.js:36-92` `primeFiles` (`filterFilesByAgentAccess`, `permissions.js:162-202`) → `rag/search.ts:52-164` per-file `/query` k=5, top-10 merge; RAG `/query` applies owner+file scope **before ranking** (`scope.py`) | source | implemented, gated |
| Multi-file collection query | RAG `/query_multiple` (`document_routes.py:1466`) | pinned image source | implemented in RAG, **unused by app** (app queries per-file) |
| Citations | `rag/search.ts:127-136` (fileId/fileName/content/relevance/pages) → `citations.ts:33-44` (minRelevance 0.45, ≤30, ≤5/file) → anchors `\ue202turn0fileN` → `client/src/utils/citations.ts`, `Web/Citation.tsx` | source | implemented |
| Authorization at boundaries | files: JWT+owner; projects: owner+tenant 404; search: `filterFilesByAgentAccess`; RAG: HS256 JWT middleware (`middleware.py`, enforced because `JWT_SECRET` presence=SET) + `scope.py` owner predicate; ownerless rows out of scope | source + presence booleans | implemented; **entity_id is caller-asserted at RAG boundary** (scope.py docstring: upstream must authorize) — relies on app-side `filterFilesByAgentAccess` + internal-only RAG port |
| Deletion/revocation | `strategies.js:180` `deleteFile=deleteVectors`; `packages/api/src/files/rag.ts:118`; RAG `delete_documents` (`document_routes.py:485`) | source | implemented |
| Stale-write fencing | `PROJECT_RESOURCES_CHANGED` 409 retryable (`projects/turn.ts:24-36`); ingestion attempt IDs order chunks (`document_routes.py:110-135`) | source | implemented |
| Embedding prerequisite | pinned `librechat-rag-api-dev-lite@sha256:c9d23bc3…` (`compose.acas.yaml:20`); provider=openai, model=`text-embedding-3-small`; `OPENAI_API_KEY` env presence=SET (value never read; **validity unverified**); pgvector `langchain_pg_embedding` = **0 rows**, 1 empty "testcollection" | read-only metadata | **gap: unproven credential; empty index** |
| Role/capability gates | default capabilities include `file_search` (`config.ts:1070-1080`; yaml omits `capabilities` → default applies); role grant: protected user role=ADMIN has `FILE_SEARCH`+`FILE_CITATIONS` permission keys | read-only DB metadata | satisfied for ADMIN |
| Keyword document search | none (Meilisearch indexes messages; RAG `/text` is extraction only) | source | **gap (vector-only today)** |

## 3. Proposed minimum change set

Reuse alone is insufficient for exactly four reasons; each maps to a small, existing-file change:

1. **G1 (blocker) — embedding credential validity.** `OPENAI_API_KEY` presence is SET in `rag_api`
   but validity is unverified (no calls permitted in this assessment); SETUP.md:72 still says the
   backend is "not connected yet." *Change:* none to code — one approved synthetic embedding test
   call (outbound privacy decision required: document bytes and queries leave the host to the
   embedding provider; self-hosted storage is not private inference). If invalid: configure an
   approved provider the pinned image already supports (`config.py:322-366`: openai, azure,
   huggingface, TEI, ollama, google, bedrock). Index is empty, so a provider/dimension switch needs
   **no reindex** today.
2. **G2 — the ACAS Documents agent lacks `file_search`.** Its saved tools are
   `[execute_code, render_document]` (Assignment C baseline). Project search activates only for
   agents whose effective tools include `Tools.file_search` (`initialize.ts:2046-2050`). *Change:*
   agent config (add `file_search`) or use an agent that has it — approval required; no code.
3. **G3 — re-embed duplicates.** RAG retains all rows across repeated ingestions of the same
   `file_id` (`document_routes.py:127-135`); attempt IDs order but don't dedupe. *Change:* call the
   existing `createVectorFileDeleter` (`packages/api/src/files/rag.ts:118`) before re-embedding in
   the lazy re-embed path (`initialize.ts:320-382` provision queue) — one existing interface, no
   new entity.
4. **G4 — retrieved chunk text is not content-filtered at search time.** Admission filters files
   (`initialize.ts` content-policy checks; `turn.ts` `assertModelBoundContent`), but
   `executeFileSearchQuery` returns raw `page_content` (`rag/search.ts:127-136`) — a document
   prompt-injection boundary. *Change:* apply the existing content-filter inspection to
   `formattedResults` in `packages/api/src/files/rag/search.ts` before formatting — smallest
   enforcement point; needs coordinator decision on filter strictness for retrieved passages.

No new entity, endpoint, store or workflow engine is proposed. Source of truth stays the File
record + chatProject membership; authorization boundary stays owner/tenant at every hop.

## 4. First acceptance checks (owning suites to extend)

1. **Authorized cited answer + insufficient evidence:** project with 2 synthetic PDFs; question
   answerable from one → answer carries `\ue202turn0fileN` resolving to that file + page;
   unanswerable question → "No results found…" tool message, no invented citation. Extend
   `packages/api/src/files/rag/` specs + a projects turn spec.
2. **Foreign user/tenant isolation:** second user queries the first user's project file_id directly
   against RAG `/query` with their own JWT → 0 rows (scope predicate); project routes → 404.
   Extend `projects/handlers.spec.ts` + RAG scope tests.
3. **Clause beyond preview truncation:** synthetic PDF whose decisive clause sits past the app's
   preview `text` limit → cited answer still finds it (proves full-bytes indexing, Q1).
4. **Same-name replacement / version-pinned citation:** re-upload same filename → new `file_id`;
   old citation still resolves to old bytes; re-embed of same file_id after G3 yields no duplicate
   chunks (count check).
5. **Failure/retry/delete fencing:** scanned/no-text PDF and unsupported type → failed status, no
   ready record, no orphaned stored upload (`withStoredUploadCleanup`); delete file → vectors
   deleted, search returns nothing; `PROJECT_RESOURCES_CHANGED` 409 retry path.
6. **Document prompt injection:** synthetic file containing instruction-like text in a retrieved
   chunk → G4 filter blocks or flags it before model context (depends on G4 decision).
7. **Honest status UI:** processing → ready/failed transitions visible in ProjectResources
   (extends existing `ProjectResources.tsx` states; client test).

## 5. Blockers / decision, commands, limits

- **Exact blocker:** server-side embedding credential validity (G1) + agent tool config (G2). Both
  need coordinator/user approval; G1 additionally needs an outbound-privacy decision (embeddings
  and answer generation send content off-host; NVIDIA free-endpoint terms do not permit
  confidential legal documents as test inputs — synthetic data only).
- **Smallest next check:** one synthetic 4-byte-text embedding call against the pinned RAG API with
  the configured credential (read-only otherwise); then a single project-conversation search.
- **Unproven, marked honestly:** entity_id authorization at the RAG boundary relies on upstream
  app checks + internal-only port (no published RAG port per SETUP.md:129); not independently
  pen-tested here (prohibited). RAG image source read in-container without booting/importing its
  server; upstream-latest behavior not substituted.
- **Commands run (all read-only):** `grep/sed` source tracing listed above; `docker exec rag_api
  sh -c 'cat/grep …'` (source files only); env **presence booleans** (`SET/unset`, values never
  printed); `docker exec vectordb psql -t -c` aggregate counts (0 embeddings, 1 empty collection);
  `docker exec chat-mongodb mongosh --eval` existence counts + role permission keys. No test
  suites run (source-only assessment; pinned Node24 toolchain available if coordinator wants the
  optional focused specs). No credentials, sessions, document text or scoped handles accessed;
  evidence notes: `/home/thaman/.cache/acas-vault-assessment/evidence-notes.md` (0600).

## Coordinator review — D1 corrections required, not a broad reassessment

**Keep:** native chat Projects + file_search + existing RAG/pgvector is the right first candidate. No new collection engine/store/framework is justified by this report. G1/G2 identify real configuration questions, not proof that all remaining contracts work.

**Do not implement the four-gap change list verbatim:**
1. **G3 is not a safe drop-in fix.** The lazy queue skips already-embedded files (`initialize.ts:352`); the proposed deleter skips unembedded files (`files/rag.ts:136`) and enforces complete ownership/safe writer-rollout guards (`:145-163`). Deleting a good index before replacement succeeds also creates a data-loss window. Trace existing provisioning/attempt cleanup and the actual duplicate-result counterexample; no guard bypass or pre-delete patch is approved.
2. **G4 conflates different protections.** The existing inspector is configured PII/pattern filtering (`protection/runtime.ts:160-190`), not a general prompt-injection detector. Returning raw passages at this function does not establish that the actual Agents provider path bypasses every model-bound policy check. Trace that path and distinguish policy enforcement, untrusted evidence and tool authority before recommending a new filter. Prefer a separate file-search-only validation agent, not adding capabilities to ACAS Documents yet.
3. **Tighten guarantee claims.** Project resource `ready` can mean eligible for lazy provisioning (`projects/resources.ts:35`), not indexed. Its version hash covers metadata, not bytes. Loader page metadata is optional (`rag/search.ts:124-149`). A turn409 and ordered attempt IDs alone do not prove stale-ingestion/delete fencing. Establish the actual contracts or label them unproven; narrow the proposed user promise accordingly.
4. **Embedding readiness needs real compatibility facts.** An env-name presence check is not credential validity; a provider enum is not installed-runtime support;0 embedding rows do not establish index/column dimension flexibility. No paid/remote embedding call, credential access or direct synthetic `/embed` write is approved.

Next is the bounded read-only D1 revision, with exact evidence and at most2 embedding paths—not another whole-repo audit or a speculative implementation. The [correction brief](../plans/2026-12-21-vault-assessment-corrections.md) defines its output/stop point. No application code, data, configuration, provider or deployment was changed by this coordinator review.
