# Assignment D — Vault reuse assessment (read-only brief)

**Authorization:** user approved a reuse-first assessment of Vault foundations3.1–3.2. This is **not** approval to implement Vault, change providers, ingest documents or build custom RAG. A/B/C are complete; do not repeat them.

**Goal:** recommend one small, usable slice: a private reusable document collection → direct upload of ordinary text PDFs/DOCX → honest processing status → collection-scoped questions with authorized, version-linked source evidence. Assess whether existing LibreChat features/configuration already supply it before proposing code.

**Deliverable:** `docs/superpowers/reviews/2026-12-21-vault-reuse-assessment.md`, target≤120 lines plus necessary evidence tables. Be specific: actual function/path references, observed contracts, exact gaps and one recommendation—not “add a vector database,” a generic architecture essay or an enterprise roadmap.

## Scope / operating rules

- Read source/configuration examples, owning tests and, where needed, deployed image source/non-secret metadata. No product/test-source edits, dependency installs/downloads, YAML/env/agent changes, database writes, document uploads/indexing, model/embedding calls or container startup/rebuild/recreation. If containers are down, continue source assessment and label runtime claims unverified.
- Optional existing focused tests/read-only health checks may settle a claim; record command/result and use pinned private Node24.22.3/npm11.13.0 for app TS. Do not rerun412 Office tests or the NDA evaluation. Do not create live fixture accounts or touch the actual user's documents/thread.
- No credentials or raw sessions: do not decrypt/use the saved OpenRouter key, inspect secret env variables or dump full Docker/Compose/env configuration. Use only allowlisted non-secret provider/model/dimension names and aggregate state; never fetch document/chunk/user text to the model for this assessment.
- Existing RAG/pgvector services are deployed, **not proof of functional ingestion/search**. Examples default to OpenAI `text-embedding-3-small`; distinguish examples from observed runtime configuration. A chat UI key is not automatically a server-side embedding credential; Nemotron chat/vision capability is not an embeddings capability.
- Synthetic data only for any proposed later validation. Current NVIDIA free-endpoint privacy terms do not permit treating confidential legal documents as safe test inputs. Identify outbound content flows, including embeddings and answer generation; self-hosted storage alone is not private inference.
- Stay on dirty `v1`; no commits/pushes, stash/worktrees, locks, migrations, cleanup guards, key rotation, image pulls/prunes or service changes. New private assessment evidence goes under `/home/thaman/.cache/acas-vault-assessment/` (dirs0700/files0600). Reports contain no actual scoped IDs/handles or secret values.

## Source map — starting points, not instructions to read the whole repo

Read `AGENTS.md`, `NEXT.md`, `feature-triage.md` section3 and `features.md` sections3.1–3.2. The latter is a Harvey reference inventory: **100,000 documents, collaboration, folders, connectors, Review Tables and exhaustive review are not agreed first-slice requirements**.

| Boundary | Start here; follow real callers and adjacent owning tests |
| --- | --- |
| Upload/auth/storage/provisioning | `api/server/routes/files/files.js`; `api/server/services/Files/{process,provision}.js`; `packages/api/src/files/{access,operations,storage}.ts`; `packages/api/src/files/provision/` |
| Vector ingestion/deletion bridge | `api/server/services/Files/VectorDB/crud.js`; `packages/api/src/files/rag/{context,search}.ts` |
| Search tool and citations | `api/app/clients/tools/util/fileSearch.js`; `packages/api/src/files/citations.ts`; existing agent tool/resource wiring |
| Existing collection/workspace candidates | `api/server/routes/projects.js`; `packages/api/src/projects/`; `packages/data-schemas/src/{methods,schema}/chatProject.ts`; `client/src/components/SidePanel/Builder/Knowledge.tsx` only as needed to locate native entry points |
| Persistent file identity / lifecycle | `packages/data-schemas/src/methods/{file,fileStorage}.ts`; `packages/api/src/files/{retention,sweep}.ts` and provision/deletion paths |
| Actual RAG runtime | `docker-compose.yml` `rag_api`/`vectordb`, digest pins in `compose.acas.yaml`; public examples in `acas.env.example`; `SETUP.md` RAG caveats |

If RAG implementation is only in the pinned image, read its source without importing/booting its server or initializing an embedder. Reference that exact image/source path; do not substitute latest upstream behavior. Public primary documentation may clarify a gap; cite version/date and mark unverified claims.

## Questions to settle — evidence, not assumptions

1. **Trace one complete existing path:** upload request → authenticated file ownership → primary bytes → extraction/chunking → index write → file/collection readiness → collection-selected search → model context → resolvable citation. Name actual routes/functions and stored fields. Where does the chain stop today? Does indexing use complete extracted text or a truncated preview?
2. **What already acts as a collection?** Compare relevant native Projects/chat projects/agent knowledge-file resources. Identify actual persistence/membership, scope, lifecycle and entry point. Do not equate a company tenant with a matter workspace, assume Projects=Vault=Spaces, or call chat attachments a reusable collection without proof. Prefer configuration/native reuse if it meets the contracts; otherwise identify the smallest missing domain layer.
3. **Authorization at every boundary:** who can add/read/search/remove a collection member? Show owner/tenant/file checks before retrieval and before content leaves the host. Can an untrusted caller supply another user's/file's ID? How do revocation/deletion affect an existing index? A UI filter, bare vector namespace or post-answer filtering is not an authorization proof. If enforcement cannot be established, mark it unproven—do not attempt live unauthorized access.
4. **Identity and evidence:** what identifies immutable source bytes/version and individual chunks? Can citations resolve to that exact authorized file plus supported page/section/paragraph/span? Do not invent stable DOCX page numbers or infer correct versions from filenames. Trace overwrite/re-upload/update behavior; distinguish latest-path aliases from version identity.
5. **Lifecycle/failures:** extraction failure, scanned/no-text PDF, unsupported type, partial indexing, duplicate retry, stale job after update/delete, and file deletion. What represents queued/processing/ready/failed, what work is durable/retryable, and what fences stale writes? Reuse existing provisions/jobs; do not propose a new generic workflow engine. Never label an empty/failed extraction ready.
6. **Embedding/search prerequisites:** which providers/loaders/backends does the pinned lite image actually include? Record configured model/dimensions and existing index dimensionality/non-empty status only through safe read-only metadata. Is the present pipeline usable without a new server credential/service? If blocked, compare at most2 realistic existing-stack-compatible paths, including an already-available keyword route if truly usable. State cost/privacy, dependencies and dimension/reindex implications. Recommend one; no silent paid fallback, new weights or destructive reindex.
7. **What can honestly be promised?** Distinguish keyword, vector and hybrid capabilities actually present; semantic top-k search is not exhaustive all-document review. Explain how missing evidence yields “not found/unsupported,” not invented citations, and how retrieved document text stays evidence rather than trusted tool instructions.

## Required report shape / stop point

1. **Recommendation first:** one smallest vertical slice and what a user can do afterward; mapping to3.1/3.2, explicit non-goals. If native/config-only reuse suffices, say so rather than inventing a backend.
2. **Reuse matrix:** capability → existing route/function/model → evidence (`path:line`/owning test) → status **implemented/configured/unverified/gap**. Keep availability distinct from ACAS validation; include the ingestion/retrieval/citation chain and privacy boundary.
3. **Proposed minimum change set:** exact existing files/interfaces to reuse or extend, any genuinely new entity/endpoint, source-of-truth and authorization boundary. Explain why reuse alone is insufficient if proposing code. This is a proposal, not an implementation-ready plan or permission to build.
4. **First acceptance checks (5–7 meaningful cases):** authorized cited answer + insufficient evidence; foreign user/tenant isolation; a clause beyond any preview truncation; same-name replacement/version-pinned citation; failure/retry/delete fencing; scanned/unsupported input. Cover document prompt injection if a concrete tool/context boundary warrants it. Name the owning suites to extend; no corpus download or thousands of trivial tests.
5. **Concrete blockers/decision:** exact missing credential capability/model/runtime/ACL contract, recommended resolution and what requires coordinator/user approval. No vague “needs more research”; identify the exact uncertainty and smallest next check. Include commands run, actual results and limits. If no safe reuse path is proved, report that honestly.

Update `NEXT.md`/`HANDOFF.md` to assessment delivered (not Vault built), link the report, and stop for coordinator review. Do not start coding, issue new deployments, expand into Spaces/Review Tables/connectors/OCR, or propose replacing LibreChat/the harness. Final reply: report path plus a few factual bullets; no generic “done.”
