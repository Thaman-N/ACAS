# Vault reuse assessment — D1 corrections (r1)

Date: 2026-12-21. Bounded read-only revision of `2026-12-21-vault-reuse-assessment.md` (preserved as
history). No implementation, credential access, embedding calls or service changes. Native Projects +
`file_search` + existing RAG remains the preferred reuse direction. Private evidence:
`/home/thaman/.cache/acas-vault-assessment/evidence-notes.md` (0600).

> **Coordinator status:** accepted as a native-first feasibility assessment, not as proof of a production-ready Vault. D/D1 are complete. The user has now authorized [Assignment E](../plans/2026-12-21-free-vault-pilot.md): zero-billing free Nemotron embeddings if usable, compatible local embedding setup otherwise, then a bounded native pilot. Paid calls remain forbidden; safe cleanup preflight is still required before indexing.

## 1. G3 corrected — the proposed pre-reembed deletion is retracted

The original G3 ("call `createVectorFileDeleter` before re-embedding") conflicts with existing
guards and must not be implemented:

- `packages/api/src/files/rag.ts:136` skips files with `embedded !== true` — exactly the files the
  lazy queue holds (`agents/initialize.ts:352-366` queues only `embedded !== true &&
  searchDestination === true`). The deleter also requires `embeddingOwnersComplete === true`
  (`rag.ts:144-146`) and a writer-rollout cutoff (`rag.ts:147-163`). These guards must not be set or
  bypassed to make a fix work.
- Pre-deleting before a replacement succeeds can destroy a good index on provider failure, and a
  concurrent older retry could erase newer work. No atomic replacement protocol exists; none is
  proposed.

**Actual contracts traced (write/delete fencing):**

| Mechanism | Source | What it actually guarantees |
| --- | --- | --- |
| Write serialization | `provision/callback.ts:100-117` `shareProvisioning` (in-flight dedupe by share key) + `withFileProvisioning` claim destination `['search', namespace]` (`:340-359`) | Concurrent duplicate provisioning of the same file/namespace is deduped within a request; failures are forgotten so a later call retries |
| Queue discipline | `initialize.ts:352-366` | Lazy re-embed only ever sees `embedded !== true` files; an embedded file is never re-queued by this path |
| Failure handling | `callback.ts:364-395` | Failed provisioning keeps the file queued for next-turn retry **and aborts the turn's tool execution** rather than searching without the file |
| Failed-attempt compensation | `files/orphan.ts:48-86` `withStoredUploadCleanup` + `:120-162` `createStoredUploadDelete` | On a caught failure with no committed record, primary + vector + code-env copies are deleted independently; vector deletion must return `deleted: true` or it throws |
| Delete-side fence | `rag.ts:118-213` `createVectorFileDeleter` | Ownership-complete + rollout-cutoff guards, per-namespace delete, 404→`/ids` absence confirmation, unconfirmed deletion throws |
| RAG write side | pinned `document_routes.py:992-1090` `store_data_in_vector_db` | **No cleanup-before-insert**; LangChain PGVector maps `ids`→nullable `custom_id` while the row `uuid` pkey is auto-generated (`pgvector.py:525-543`) → re-ingestion inserts duplicate rows |
| RAG query side | `document_routes.py:71-84` `_apply_distance_threshold` | Distance filter only — **no query-time dedupe** |

**Fencing claim corrected:** `PROJECT_RESOURCES_CHANGED` (409, `projects/turn.ts:24-36`) is a
turn-admission consistency check, not an ingestion/delete fence; RAG attempt IDs attach identity and
order rows for the context endpoint only. The real fences are the app-side provisioning
serialization above and the delete-side ownership guards.

**Precise remaining counterexample (labeled, not patched):** if the process dies after RAG commits
rows but before the File record updates (crash window; a lost response *with* cleanup running is
compensated by `withStoredUploadCleanup`), the record stays `embedded:false` while rows exist; the
next turn's lazy re-embed re-ingests the same `file_id`, RAG retains both attempts' rows, and
`/query` can return duplicate passages (no dedupe). Narrow crash window; no atomic replace protocol
exists. **Recommendation: no source patch** — no gap was established on the normal paths, and no new
job engine should be designed. Residual risk is documented, not fixed.

## 2. G4 corrected — policy filtering is not prompt-injection detection; extra filter retracted

- `protection/runtime.ts:160-190` compiles **configured** PII/pattern policies per surface
  (messages, prompts, files, `toolArguments`, …). A configured regex blocking a sample phrase would
  not establish injection safety.
- The Agents loop **does** enforce configured policy on the exact provider payload at every
  chat-model call: `createModelBoundChatModelCallback` (`middleware/modelBoundContent.ts:3245-3340`;
  aliased in `api/server/controllers/agents/client.js:183,2095-2116`, registered at `:4979,:5822`).
  Its `handleChatModelStart` inspects the exact message batches — **including tool messages** — with
  `raiseError: true` and fail-closed `FatalModelBoundPolicyError`. It runs only when
  `hasModelBoundContentProtection` is satisfied (filters or legacy PII configured).
- Therefore the original G4 claim ("retrieved chunk text reaches the model unfiltered") is
  **retracted as a missing-check claim**: when filters are configured, the provider-call callback
  covers tool messages too; when none are configured, there is no configured policy to bypass.
- What remains true, kept separate: (a) policy enforcement ≠ prompt-injection detection — no
  technical detector exists; retrieved text is untrusted evidence delivered as tool output, and
  treating it as data rather than instructions is a model-behavior property, not an enforceable
  filter; (b) tool authorization is separate (capability + role grant + `filterFilesByAgentAccess`).
  **The proposed extra filter in `rag/search.ts` is retracted**; DLP-style filtering does not "solve"
  prompt injection.
- Planning preference carried forward: first functional validation should use a dedicated
  **file-search-only** agent, leaving ACAS Documents and its code/render tools unchanged. No agent
  is created or edited here.

## 3. Native contracts, stated accurately

| Claim | Actual source | Established guarantee | Remaining limitation |
| --- | --- | --- | --- |
| Readiness | `projects/resources.ts:35` admits `searchDestination:true` with `embedded:false`; UI `ProjectResources.tsx:85-92` | "Ready" = **selectable / lazily provisionable** (queued for embedding at turn start), not "already indexed" | Indexing status is the separate `embedded` flag, set only after RAG confirms (`callback.ts:354-366`); extraction/preview status is the separate File `status`/`previewError` lifecycle. UI "ready" can precede any indexed rows |
| Empty extraction | pinned `store_data_in_vector_db` (`document_routes.py:992-1090`) | No explicit empty-chunk guard found in the embed path (the "Ensure documents list is not empty" checks at `:461,:1343,:1495` belong to other routes) | A no-text/scanned PDF could report success with 0 chunks → `embedded:true` with nothing searchable. **Unverified by execution** (no calls permitted); smallest check = synthetic no-text PDF via the normal authenticated upload once a provider is approved |
| Identity | `multer.js:36` server `crypto.randomUUID()` per upload; code-output snapshots mint new `file_id`s (`process.ts` `v4()`); `canonicalResourceVersion` (`resources.ts:82-110`) | file_id→bytes is create-once with new-id-on-rewrite patterns; project `version` hashes file **state** (embedded/context/timestamps/bytes/status), not source bytes | No DB constraint proves file_id→bytes immutability; `version` is not a content hash and is not exposed in citations |
| Citations | `rag/search.ts:124-149` emits page refs only for valid numeric `metadata.page`; pinned loaders: PDF→`SafePyPDFLoader` (per-page `metadata.page`, 0-based, app +1), DOCX→`Docx2txtLoader` (no page metadata) (`document_loader.py` `get_loader`) | **PDF** citations can promise file + page (loader-dependent); **DOCX** citations promise file + passage text only | No DOCX page/span promises; page numbers are loader-dependent, not layout-guaranteed |
| Authority | `tools/rolePermissions.ts:73-104` `checkToolRolePermission` → `checkAccess` with `Permissions.USE`; `:320-343` `resolveToolRoleGrants` | Effective booleans read through the gate logic (non-secret values): ADMIN `FILE_SEARCH={"USE":true}`, `FILE_CITATIONS={"USE":true}`; the default **USER** role also currently has `{"USE":true}` for both | Permission **keys** alone would not prove this — values were read. Both ADMIN and USER currently grant file search/citations; a hardened deployment could revoke USER. No live authorization probes performed |

## 4. Embedding prerequisite, made actionable (no calls made)

**Path A — configured provider (recommended first):** pinned `librechat-rag-api-dev-lite@sha256:c9d23bc3…`
(`compose.acas.yaml:20`). Installed in-image: `openai 2.54.0`, `langchain-openai 1.3.2` (also
`langchain-ollama`, `langchain-google-genai`, `langchain-aws`/`boto3`). Configured:
`EMBEDDINGS_PROVIDER=openai`, `EMBEDDINGS_MODEL=text-embedding-3-small` (1536 dims); chunking
`CHUNK_SIZE=1500`/`CHUNK_OVERLAP=100` (`config.py:81-82`). Runtime requirement: outbound HTTPS from
`rag_api` to the provider with a valid server-side key (env presence SET; validity unverified).
Privacy/cost: chunks and queries leave the host to the provider; per-token cost; needs user approval
and budget. **DDL metadata:** the `embedding` column is declared plain `vector` (no dimension
modifier; `format_type` = `vector`) and indexes are only btree pkey(`uuid`) + GIN(`cmetadata`) — **no
ANN index** — so a provider/dimension change needs **no DDL even with rows** (0 rows today), but
search is an exact scan (scale limit) and mixed dimensions in one column would break queries.

**Path B — local/self-hosted (not currently available):** the pinned image supports the Ollama
provider (`config.py:216,279-282`; `langchain-ollama 1.1.0` + `ollama 0.6.5` client installed,
`OLLAMA_BASE_URL` default `http://ollama:11434`), but **no Ollama service exists in the stack and no
model weights are present**; `sentence-transformers`/`torch`/`transformers` are **not installed**, so
the HuggingFace local path would download unpinned weights at runtime. Path B therefore requires a
new service + model download + egress rules — it must not be claimed as already available.

## 5. Corrected native-first slice and smallest next check

**Genuinely necessary:** (1) G1 — validate the already-configured embedding credential with one
approved synthetic call (no code change); (2) G2 — use a dedicated **file-search-only** agent for
first validation (ACAS Documents unchanged; agent config approval). **Not required patches:** G3
(retracted; residual crash-window duplicate risk documented) and G4 (retracted; configured-policy
enforcement already covers tool messages at the provider call; injection resistance is not a
filter-solvable property).

**Remaining unproven:** credential validity; empty-extraction honesty (no-text PDF → 0 chunks);
crash-window orphan duplicates; depth of upstream entity_id authorization.

**Exact smallest next check:** with an approved provider and budget, upload one synthetic text PDF
through the **normal authenticated app lifecycle** (upload → add to Project → status → one question
in a project conversation with the file-search-only agent) and verify upload→Project→status→search→
citation in a single pass. A direct `/embed` call with an invented owner/file ID is explicitly not
the check: it can leave orphan rows and proves nothing about upload→Project→citations. No such call
is authorized now.

**Commands run (all read-only):** source `grep/sed` tracing (paths above); `docker exec rag_api sh -c`
on pinned-image source and `pip list` (package names/versions only); env **presence booleans** only;
`docker exec vectordb psql -t -c` DDL/aggregate metadata (`format_type`, `pg_indexes`, row counts);
`docker exec chat-mongodb mongosh --eval` role permission **values** (booleans/objects, non-secret).
No test suites run; no repository files changed; services untouched (15 containers still up).

## Coordinator review — accepted for prototype planning

- Accept the G3/G4 retractions. Source spot checks confirmed the lazy-provisioning path, guarded vector deletion and the exact-provider callback's awaited/fail-closed inspection. No new pre-delete/dedup/filter patch is justified for the proposed first pilot.
- Accept native Projects + existing RAG/file_search as the first candidate, with a separate file-search-only agent and the original ACAS Documents agent/thread unchanged. This is proposed configuration/validation, not a new Vault engine. Preserve the report's readiness, page, identity, crash-recovery and scale limitations.
- **Cleanup gate before any index write:** `librechat.acas.yaml` currently sets retained-file cleanup but does not set `fileConfig.vectorOwnershipTrackingStart`. The deleter receives the effective cutoff (`api/server/services/Files/VectorDB/crud.js:14-19`) and requires it plus complete tracked ownership (`packages/api/src/files/rag.ts:145-163`). The next pilot must verify effective configuration and supported writer/rollback compatibility before promising successful fixture deletion. This separate vector cutoff is not covered merely by the earlier retained-file rollout. Do not set an arbitrary historical cutoff, bypass guards or create test vectors first and investigate deletion afterward. Include this as a preflight gate in the pilot job, not another broad assessment.
- **Provider decision required:** installed/configured OpenAI embeddings may incur charges and credential validity is unproven. Current free Nemotron chat is not the embedding provider. No paid call, new provider/model runtime, key reuse, agent edit or ingestion is authorized by this review. Ask the human for the spending/provider constraint before assigning the write-side pilot.

D/D1 are closed as assessments. There is no production Vault completion claim, no new legal benchmark, and no application/runtime change from this coordinator review.
