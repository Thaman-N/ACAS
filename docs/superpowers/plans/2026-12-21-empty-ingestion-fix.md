# Empty Ingestion Fix Implementation Plan — Assignment F

> **For agentic workers:** Use superpowers:executing-plans, systematic-debugging and test-driven-development. Execute inline. **Own the implementation design, test strategy, source packaging and candidate preparation.** Make routine decisions yourself; don't return another broad assessment or seek approval for ordinary implementation details.

**Goal:** a supported document with no extractable/searchable text must fail ingestion honestly, never become `embedded:true` with zero chunks.

**Architecture:** fix the existing native RAG ingestion boundary after actual text preparation and before embeddings/storage. Reuse its failure response and the application's existing guarded cleanup. No second parser, OCR, replacement RAG engine or new indexing lifecycle.

**Tech Stack:** deployed Python RAG service, its existing libraries/tests, a minimal reproducible candidate derived from the same pinned image.

**Spec/approval:** user approved this narrow bug fix after the [reviewed Assignment E report](../reviews/2026-12-21-free-vault-pilot.md#coordinator-review--backend-accepted-partial). Source/tests and an isolated candidate build are authorized. **Live deployment is not authorized yet.**

## Global constraints

- Zero billing/cloud inference; keep local Qwen embeddings, existing model/data and private pilot agent unchanged. No model switching or Nvidia availability project. Its catalog-absence claim is already corrected.
- Preserve API contracts, auth/tenant/owner checks, original data and every cleanup guard/cutoff. No live database writes, backfills or repairs; no production container/config/image changes.
- No dependencies/base-version upgrades, host changes, commits/pushes, stash/worktrees, volume deletion or pruning. Work on dirty `v1`; pre-edit copies are necessary because baseline files can be untracked.
- Tests/candidate containers must be isolated from live datastores, credentials and user mounts. Reuse existing upstream suites/fakes; no heavy new test framework. Private evidence: `/home/thaman/.cache/acas-empty-ingestion-fix/` (dirs0700/files0600).

## Review focus / required regression coverage

1. Empty/whitespace prepared content: failure, **zero embedding calls and zero vector writes**.
2. Valid content with blank pages/chunks: still succeeds; source order and original page metadata preserved.
3. Error propagation: `/embed` reports failure through the existing contract, not merely an empty success receipt; distinguish no-text from an unknown file type.
4. Application boundary: failure cannot create a successfully indexed File record; existing native provisional-upload cleanup remains effective.
5. Shared paths: the guard covers applicable ingestion modes/callers without breaking valid PDF/DOCX/TXT, ownership or normal error handling.

## Task1 — implement and prove the smallest native fix

**Starting point:** pinned RAG image `registry.librechat.ai/librechat-ai/librechat-rag-api-dev-lite@sha256:c9d23bc3ae380676d6c502e4a8357b55b6fb10f17d580c165084982e68f5d040`, `/app/app/routes/document_routes.py`, `store_data_in_vector_db` and `embed_file`. It currently returns a success dictionary with `ids:[]`; the route accepts that. Don't edit the running container.

**Files:** keep the integration under `integrations/rag-api/` (source overlay, focused tests, Dockerfile and license/provenance). Choose the concrete layout to fit upstream tests; document your choices. Only change an app-side boundary if demonstrably necessary, follow `AGENTS.md` layering, and explain why the service fix alone is insufficient. Don't copy/import a whole new engine.

**Interface:** preserve the existing `/embed` request/response and native failure-consumer contract. Supported no-text inputs must not be mislabeled as an unsupported format; no new public API design is needed.

- [x] Establish exact pinned source/license provenance and relevant callers/tests. Map your concrete files/interfaces and verification commands in worknotes before editing; no second approval loop for routine choices. Capture pre-edit source fingerprints/diffs. Settle root cause from the actual preparation/result path, not filename heuristics. **[DONE — worknotes + pre-edit fingerprints in /home/thaman/.cache/acas-empty-ingestion-fix/ (SHA256SUMS-pre-edit.txt); root cause settled by read-only probe on the pinned image (blank PDF -> raw doc page_content="" -> splitter drops -> docs=[] -> truthy success dict ids:[]). Callers mapped: /embed, /local/embed, /embed-upload + app crud.js uploadVectors.]**
- [x] Add permanent targeted regressions covering the five contracts above. Reuse the owning upstream test patterns and isolated embedding/vector fakes; fixtures must be self-contained, not depend on private caches. Assert functional behavior, not source-text presence. Capture genuine assertion RED against unmodified pinned code; environment/import failure is not RED. **[DONE — integrations/rag-api/tests/ (conftest.py harness + fixture_docs.py self-contained generators + test_empty_ingestion.py, 12 tests mapped to the 5 contracts). Genuine RED on unmodified pinned source: 7 failed / 5 passed, all assertion failures (e.g. assert 200 >= 500); log red-control.log.]**
- [x] Implement the minimal shared validation/error propagation. Preserve valid partial-blank documents and supported metadata; avoid unrelated refactoring, filtering policies, deduplication, migrations or API changes. **[DONE — one guard in store_data_in_vector_db (after preparation, before embeddings/storage) returning None for empty/all-blank preparation + annotation -> Optional[dict]. Overlay: integrations/rag-api/overlay/app/routes/document_routes.py (only changed file; 42-line diff). No caller edits, no API changes.]**
- [x] Run regressions GREEN plus relevant owning suites. Verify the actual route failure and application's existing failure/cleanup behavior at an appropriate isolated boundary. Be explicit where real code versus mocks is exercised. No need to rerun the whole Office evaluation or claim normal chat was tested. **[DONE — GREEN 12/12 (green-source.log); owning upstream suite 297 passed with identical 15 environmental failures before/after (diff-verified, upstream-base.log vs upstream-patched.log); app cleanup suites 361/361 (app-suites.log). Real-vs-fake boundary documented in conftest.py and the report.]**

## Task2 — prepare a reviewable candidate, do not deploy

- [x] Build a private candidate from the **same pinned RAG base**, copying only the necessary reviewed source overlay. No package installation/upgrades or live image-tag replacement. Audit the narrow build context for env/runtime/credential artifacts; retain license and exact source/image provenance. **[DONE — integrations/rag-api/Dockerfile.candidate: FROM pinned digest c9d23bc3... + one COPY of the overlay file; no package installs; context audited (7 files, no env/credential artifacts); MIT license retained (LICENSE.upstream from the image).]**
- [x] Run the relevant tests/probe against the candidate artifact, not just host files. The unmodified base/control must reproduce the failure, candidate must reject empty ingestion and preserve positive controls. Use the smallest valid isolated setup; no live DB/owner/model credentials or hidden network calls. **[DONE — artifact level: tests inside candidate acas-rag-api:empty-ingestion-fix-candidate (sha256:3b20e80e...) => 12 passed; same tests inside plain pinned base => 7 failed / 5 passed (control reproduces the failure). All runs --network none with pre-fetched wheels; no live DB/credentials. Logs artifact-candidate.log / artifact-base-control.log.]**
- [x] Self-review the complete semantic diff, including new/untracked files; remove unnecessary scaffolding. Record exact build/test commands, outcomes and candidate image ID so the coordinator can review without reconstructing your session. **[DONE — semantic diff reviewed (annotation + 24-line guard only); 7 integration files all necessary, no scaffolding; exact commands/outcomes/candidate ID recorded in the report and integrations/rag-api/README.md.]**
- [x] Write `docs/superpowers/reviews/2026-12-21-empty-ingestion-fix.md` (target≤80 lines plus commands): root cause; chosen files/interfaces; before/after behavior; actual RED/GREEN test names/counts; route/app cleanup proof and mock limitations; source/base/candidate IDs; license; risks; **not deployed**. Update `NEXT.md`, `HANDOFF.md`, relevant integration/provenance docs and this checklist. Return report path plus a short factual summary. **[DONE — docs/superpowers/reviews/2026-12-21-empty-ingestion-fix.md written; NEXT.md, HANDOFF.md, integrations/rag-api/README.md and this checklist updated. NOT deployed.]**

**Escalate only substantive changes:** required dependency/contract/security/lifecycle redesign, inability to isolate from live data, or an unresolvable verification failure. Otherwise finish the tested patch/candidate autonomously. No additional routine planning approval is needed. Deployment follows coordinator review; do not switch embedding models, restart production or describe this patch as full Vault/chat verification.

**Plan self-review:** one failure boundary, explicit negative/positive/cleanup contracts, native source and same-base candidate, no inference costs or production mutation. Implementation details deliberately delegated. No independent planning-review tool available.
