# Empty Ingestion Rollout Plan — Assignment G

> **For agentic workers:** Use superpowers:executing-plans inline. Own routine rollout/test decisions and finish the job; return one factual report, not another assessment.

**Goal:** deploy the reviewed no-text-ingestion fix and verify real upload failure/cleanup plus valid-document preservation.

**Architecture:** promote the exact tested local candidate and recreate only `rag_api`, retaining the existing Ollama model, credentials policy, ownership cutoff and four-overlay deployment. No source changes or dependency upgrades.

**Tech Stack:** existing Docker/Compose, native application file/Project APIs, existing local embeddings and guarded cleanup.

**Spec/authorization:** [Assignment F](../reviews/2026-12-21-empty-ingestion-fix.md) passed coordinator review; the user asked to resume the correctness work and reserves pipeline optimization for themselves. This authorizes this bounded rollout/verification and failure rollback. No more routine approval is needed.

## Global constraints

- Approved candidate: `acas-rag-api:empty-ingestion-fix-candidate`, exact image ID **`sha256:3b20e80e7dc996538754e30e92109f4bd19f01ecdbb16816f18392faa49f2cdb`**; reviewed `/app/app/routes/document_routes.py` SHA256 **`91b9892a064fafafd96ced5ae60d78161f13b7f5ca30b53ed4bbd0dc7c90bc89`**. Do not rebuild/substitute a different artifact on drift.
- **User owns pipeline optimization.** No chunking, retrieval, reranking, embedding-model/dimension, thresholds, performance or model-selection changes. No new frameworks/OCR or other pre-existing ingestion fixes.
- Zero API billing/cloud inference. Preserve local `qwen3-embedding:0.6b`,1024 dimensions, RAG OpenAI keys empty, `OLLAMA_NO_CLOUD=1`, current cutoff and all access/network/resource guards. No keys/sessions copied, limits changed or flags bypassed.
- No commits/pushes, branch/worktree changes, volume deletion, image/cache prune, package/base upgrades or protected user/file/agent changes. Private evidence: `/home/thaman/.cache/acas-empty-ingestion-rollout/` (dirs0700/files0600).

## Review focus

1. Wrong artifact: verify exact image and actual running source hash.
2. False-negative upload test: same-config positive controls must succeed, not just blank inputs fail.
3. Provisional garbage: native failed-upload cleanup leaves no indexed/File/primary residue.
4. Valid inputs/data: source metadata, local model and protected data remain unchanged.
5. Failed rollout: restore only the prior RAG image reference, never default-OpenAI settings/cutoff.

## Task1 — promote the reviewed artifact, RAG only

- [x] Record fresh baseline: running RAG/API/embedding and other service identities, mounts, non-secret provider/model settings, current index/data invariants and protected original account/thread/agents/files. Preserve `compose.acas.yaml`. Don't assume old totals are current or inspect user text/secret values. If stacks are down, restore the existing zero-billing stack with all four overlays and existing local images; don't revive default-OpenAI settings or rerun model setup. **[DONE — baseline.txt in /home/thaman/.cache/acas-empty-ingestion-rollout/ (16 containers, mounts=0 for rag_api, config hashes, env flags, DB/index invariants, protected data, uploads listing); compose.acas.yaml preserved (pre-compose.acas.yaml).]**
- [x] Verify candidate ID/source fingerprint, current local backend readiness and lack of observed active ingestion before interruption. Preserve the actual old RAG image reference/ID for rollback. Do not mistake an empty map imported in a separate process for the running server's activity state. **[DONE — candidate image sha256:3b20e80e... and source SHA 91b9892a... verified exact; old running source 933631d1... recorded; embeddings healthy with qwen3-embedding:0.6b; 0 ingestion log lines / 0 upload POSTs in prior 30 min (running server logs, not a separate process).]**
- [x] Give the approved candidate a unique private local tag and set only `rag_api.image` plus `pull_policy: never` in `compose.acas.yaml`. Keep every environment/volume/provider/cutoff setting intact. Validate Compose without printing expanded secrets, then recreate only RAG: **[DONE — private tag acas-rag-api:empty-ingestion-fix-20261221T183622Z; compose.acas.yaml delta = rag_api image + pull_policy:never + provenance comments only (diff-verified); config -q OK; rag_api-only recreate exit 0.]**
  ```bash
  docker compose -f docker-compose.yml -f compose.acas.yaml \
    -f integrations/compose.render-tool.yaml -f integrations/compose.embeddings.yaml \
    up -d --no-deps --no-build --pull never --force-recreate rag_api
  ```
- [x] Verify running image ID and source SHA exactly match the approved candidate, local provider/model/empty key flags are unchanged, and services recover within a bounded startup window. No API/CodeAPI/renderer/database/admin/model-runtime recreation. On failure, restore only the prior RAG image reference and recreate RAG with the same local/zero-billing configuration; do not restore old pre-E config files or remove the cutoff. **[DONE — running image ID sha256:3b20e80e... and source SHA 91b9892a... exact; env flags unchanged (ollama provider/model/baseURL, OpenAI keys empty); boot clean ~12s; /health UP; 15/15 non-target container IDs identical. Rollback reference preserved in compose comments.]**

## Task2 — native smoke, supported cleanup, report

- [x] Use freshly identified disposable synthetic resources with normal authenticated APIs and existing auth helpers. Never reuse disposed fixture sessions, impersonate the actual owner, import skills or copy the owner's provider key. No chat-provider credential is needed for these ingestion/backend checks. **[DONE — fresh fixture user via normal registration/login (new @example.invalid identity; E sessions disposed); no impersonation/skills/key copy; no chat credential used.]**
- [x] Through the **application upload path**, verify blank PDF and whitespace-only text fail honestly and leave no successful indexed File record, vector rows or orphaned primary upload. Use the source warning/response to distinguish the new validation from unrelated auth/backend failure. Unit embedding/write counters were proved in F; don't invent live instrumentation claims. **[DONE — blank PDF and whitespace TXT both HTTP 500 through the app upload path; rag warning 'Ingestion rejected: no extractable text' logged per attempt (new validation distinguished from auth/backend failure); 0 File records / 0 vector rows / no primary bytes after both.]**
- [x] With the same configuration, verify ordinary DOCX and a PDF with a blank first page/nonempty second page still index and are retrievable through native Project/file-search resolution. Preserve exact source bytes/IDs; PDF source page must remain2, DOCX file+passage has no invented page. No relevance-threshold tweaks or model-quality bake-off. **[DONE — DOCX embedded (1 chunk, no page metadata); blank-first-page PDF embedded (1 chunk, page metadata 1 => citation pages [2] via native search, relevance 0.683 cited; DOCX 0.68 pages []); stored sha256 == fixture sha256 both; project attach + native getProjectFiles/executeFileSearchQuery resolution.]**
- [x] Clean only the disposable files/projects/users/agents through supported fenced paths; verify their scoped vectors/records/bytes are absent and original data preserved. Prefer normal self-deletion; if supported operator cleanup truly requires offline coordination, a brief idle API stop/start is allowed **for cleanup only**, not recreation/config changes—report that interruption honestly. Never bypass a refusing guard or erase raw DB/object rows. Keep existing owner pilot agent and original Documents agent. **[DONE — guarded DELETE /api/files 2/2 (failedFileIds []), project DELETE 200, normal self-deletion DELETE /api/user/delete 200 (no operator CLI, no API stop); verified user/files/project 0, vectors 0 rows, bytes gone, old token 401, credentials scrubbed, my empty uploads dir removed.]**
- [x] Verify health, protected data/agent/config invariants and non-target identities. Do not demand a globally empty index or fixed historical file count: preserve any non-test data added since earlier reports. No retrospective repair/backfill of old false-ready records is authorized. **[DONE — chat/config/admin 200, RAG health UP, embeddings healthy (qwen3-embedding:0.6b loaded); owner user/conversation/Documents agent/pilot agent present; 34 files/52 messages/1 user = baseline; 15/15 non-target IDs identical; pre-existing non-test uploads dirs untouched; no retrospective repair.]**
- [x] Write `docs/superpowers/reviews/2026-12-21-empty-ingestion-rollout.md` (target≤70 lines plus commands): DEPLOYED/ROLLED_BACK/BLOCKED, old/new IDs and rollback, precise config delta, real negative/positive results, cleanup/preservation/health, actual commands/exit codes, residuals and limits. Update `NEXT.md`, `HANDOFF.md`, integration/provenance/setup status. Full model-generated cited chat and legal/RAG quality remain unverified unless separately evidenced; this job does not test or optimize them. **[DONE — docs/superpowers/reviews/2026-12-21-empty-ingestion-rollout.md written (DEPLOYED); NEXT.md, HANDOFF.md, SETUP.md, integrations/rag-api/README.md and this checklist updated.]**

**Stop:** unexpected artifact/source drift, active work that cannot be safely drained, protected-data mismatch, unsafe cleanup or required changes outside this contract. Otherwise complete rollout and supported verification autonomously. No retesting every old suite or research loop. Rollback must retain local embeddings, empty OpenAI keys and the audited vector cutoff.
