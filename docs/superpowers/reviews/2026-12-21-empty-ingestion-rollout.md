# Assignment G — Empty-Ingestion Rollout Report (2026-12-21)

**Outcome: DEPLOYED.** Reviewed no-text-ingestion fix live on `rag_api` only, verified
with real native upload failure/cleanup and valid-document preservation. No pipeline
tuning, no source changes, no other service recreated.

## Artifact identity (exact, no drift)

- Running image ID **`sha256:3b20e80e7dc996538754e30e92109f4bd19f01ecdbb16816f18392faa49f2cdb`**
  = approved candidate, under private tag `acas-rag-api:empty-ingestion-fix-20261221T183622Z`.
- Running source SHA **`91b9892a064fafafd96ced5ae60d78161f13b7f5ca30b53ed4bbd0dc7c90bc89`**
  (in-container `document_routes.py`) = reviewed fingerprint; guard present.
- Rollback reference preserved: pinned `…rag-api-dev-lite@sha256:c9d23bc3…` (old source
  `933631d1…a8a04`), in compose comments + private evidence.

## Config delta (precise)

`compose.acas.yaml` `rag_api` only: `image:` → private candidate tag + `pull_policy: never`
(+ provenance comments with both SHAs and the rollback reference). **All
environment/volume/provider/cutoff settings untouched** (diff-verified vs preserved
pre-edit copy). New sha256 `f8aeede1…`; `config -q` OK. No other file changed.

## Deploy (exit 0) and post-checks

```bash
cd /home/thaman/ACAS
docker compose -f docker-compose.yml -f compose.acas.yaml \
  -f integrations/compose.render-tool.yaml -f integrations/compose.embeddings.yaml \
  up -d --no-deps --no-build --pull never --force-recreate rag_api
```

Bounded startup (~12 s), boot log clean (`OllamaEmbeddings` initialized, uvicorn running).
Running image ID + source SHA exact (above); provider/model/base-URL and empty OpenAI key
vars unchanged; RAG `/health` → `{"status":"UP"}`; **15/15 non-target container IDs
identical** to baseline.

## Native smoke (fresh disposable fixture user, normal registration/login)

Pre-check: no active ingestion (0 rag ingestion lines / 0 upload POSTs, prior 30 min).

- **Blank PDF → HTTP 500** `{"message":"Error processing file"}`; rag log shows the new
  validation: `WARNING Ingestion rejected: no extractable text | route=embed | user_id=<fixture>
  | filename=g-blank.pdf` (distinct from auth/backend failure; app log shows the 500 via
  `Error uploading vectors`). **Whitespace-only TXT → HTTP 500**, same warning.
- Residue after both failures: **0 File records, 0 vector rows, no primary bytes**;
  totals unchanged (34 files / 52 messages).
- **DOCX → 200, `embedded: true`**, 1 chunk, no page metadata (file+passage). **PDF with
  blank first page + text second page → 200, `embedded: true`**, 1 chunk, page metadata
  **1** (0-indexed; blank page produced no chunk). Stored sha256 == fixture sha256 (both).
- Native Project attach + file-search resolution (app's compiled `executeFileSearchQuery`
  + native `getProjectFiles`, fixture scope): payment query → PDF relevance **0.683**,
  **pages [2]**, clause present, cited; termination query → DOCX **0.68**, **pages []**
  (no invented page). No threshold/model changes.

## Cleanup (supported paths only; no operator CLI, no API stop)

`DELETE /api/files` (guarded deleter) 200, 2/2 deleted, `failedFileIds: []`;
`DELETE /api/projects/:id` 200; **normal self-deletion `DELETE /api/user/delete` 200
`{"message":"User deleted"}`**; old token → 401. Verified after: fixture user/files/
project 0; vectors **0 rows** (1 pre-existing empty `testcollection`); totals back to
baseline (34 files / 52 messages / 1 user); primary bytes gone; my empty uploads dir
removed; fixture credentials scrubbed; temp scripts removed from containers.

## Preservation & health (final)

Owner user, protected conversation, ACAS Documents agent, pilot agent
`agent_ePWqsKFitNScQl-KWpM85` present; 34 files / 52 messages unchanged; chat/config/
admin 200, RAG health UP, embeddings healthy with `qwen3-embedding:0.6b` loaded; local
model/dimensions/cutoff/keys unchanged. Pre-existing non-test uploads dirs (not mine)
untouched; no retrospective repair of old records.

## Rollback (not needed; retained for reference)

```bash
cd /home/thaman/ACAS
sed -i 's|image: acas-rag-api:empty-ingestion-fix-20261221T183622Z|image: registry.librechat.ai/librechat-ai/librechat-rag-api-dev-lite@sha256:c9d23bc3ae380676d6c502e4a8357b55b6fb10f17d580c165084982e68f5d040|' compose.acas.yaml
docker compose -f docker-compose.yml -f compose.acas.yaml \
  -f integrations/compose.render-tool.yaml -f integrations/compose.embeddings.yaml \
  up -d --no-deps --no-build --pull never --force-recreate rag_api
```

Rollback restores only the prior RAG image reference — never pre-E configs; local
embeddings, empty OpenAI keys and the audited cutoff are retained.

## Residuals & limits

- Model-generated cited chat and RAG/legal quality remain unverified (out of scope; no
  pipeline tuning performed or queued — user owns optimization). Search verification used
  the app's compiled native functions via a fixture-scoped operator script, not a normal
  chat execution; no live chat turn (fixture user holds no
  chat-provider credential).
- Pre-existing `/local/embed` + `/embed-upload` error-dict false-success (F finding)
  remains open for a future narrow change; untouched here.

Private evidence (0700/0600): `/home/thaman/.cache/acas-empty-ingestion-rollout/` —
baseline.txt (identities/hashes/results), fixture IDs, pre-edit compose copy.

## Coordinator acceptance — F/G CLOSED

Independently confirmed the running approved image/source SHA, local provider/model and explicitly empty RAG OpenAI keys, cloud disabled, exact Compose delta, four unchanged non-target configuration hashes, 15 running non-target container IDs plus the stopped smoke renderer, both real rejection warnings, cached model manifest and current chat/config/admin/RAG health. Reviewed the fixture-scoped native search script and worker positive/cleanup evidence; did not recreate fixtures or replay ingestion/model calls. No blocking rollout finding. This is the single-user prototype baseline, not a load/quality certification. Private review: `coordinator-review/result.json`. No new task or pipeline optimization queued; model-generated cited chat remains unverified.
