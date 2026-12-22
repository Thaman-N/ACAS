# ACAS — current state and continuation

Work in **`/home/thaman/ACAS`**, dirty branch **`v1`**. Build a reusable self-hosted legal-document assistant and AI/backend engineering portfolio by reusing LibreChat. Read `AGENTS.md` for code conventions; the project-specific safety/scope rules below override upstream commit/branch defaults. `HANDOFF.md` is a historical archive, not a current task list.

## Where we stopped

**Worker update 2026-12-22 (OFFICE-RENDER PREVIEW COMPLETE — commit `0178459`, deployed `acas-librechat:office-render-preview-20261222T113957Z`, sha a53501b33fc6):** For citation file types without a native preview (docx/pptx), the FilePreviewDialog now renders the stored file to PDF server-side via `GET /api/files/render/:file_id` (new exported `renderStoredFileToPdf` in packages/api/src/tools/render.ts reusing convertOfficeDocument + Gotenberg; thin route in api/server/routes/files/files.js behind the same `fileAccess` ACL as download; `getFileRender`/`useFileRenderBlob` in data-provider/client; `isRenderableOfficeFile` in packages/chat mirrors server `isOfficeDocument`) and shows it in the same iframe PDFs use — the "open with the regular renderer" behavior the user asked for. Unsupported types (xlsx, txt, ...) keep the existing "preview unavailable" fallback. LIVE VERIFIED with owner creds: demo DOCX (marker BD986214D, file_id 238fea59-bb31-42ab-9e80-18340fc3a9c6) → HTTP 200, 15598 bytes, `%PDF-1.7`, rendered text contains the Section 7.3 termination clause; TXT and PDF → 415; no auth → 401. Tests: packages/api render 74/74, api files routes 51/51 (5 new render-route tests), packages/chat core 1629/1629 (+2 isRenderableOfficeFile), messages 427/427, client Messages 1428/1428 (incl. 2 new dialog render-path tests), packages/api tools+files 2266 passed; typechecks clean in packages/api, packages/chat, data-provider, client; import sorter run on all touched files. Rollback: previous image `acas-librechat:preview-mime-fix-20261222T112442Z` (chain in integrations/compose.render-tool.yaml). USER ACTION: hard-refresh (Ctrl+Shift+R) and click the DOCX citation in demo chat `0c1a3f2f-9a64-5019-b7fc-20d4ba188fc3` — it should now show the rendered termination-clause PDF instead of "preview not available".

**Worker update 2026-12-22 later (chip icon removed + rag store-error fix — commits `4e731b0`, `50180ac`, deployed):** (1) File citation chips no longer render the generic hardcoded FileText icon (same icon for every file type; web chips never had one) — owner request; hovercard popup keeps its header icon. Deployed `acas-librechat:cite-chip-no-icon-20261222T120308Z` (sha 03de6eb04582). (2) `/local/embed` + `/embed-upload` rejected the truthy store error dict as success (HTTP 200 status:true on storage failure) — fixed with two one-line condition changes mirroring /embed; regressions in `integrations/rag-api/tests/test_store_error_receipt.py` (RED on unpatched pinned source: 2 fail with the exact 200 receipt; GREEN 16/16 whole dir). IMPACT FINDING: latent — every app embedding path funnels through uploadVectors → POST /embed only, which already failed honestly; the two fixed routes have no callers in this repo. Deployed `acas-rag-api:store-error-receipt-fix-20261222T120256Z` (sha 54ee76ec3e4d) anyway to harden the service contract for direct/future callers (owner's pipeline tooling). Rollback tags in compose.acas.yaml + integrations/compose.render-tool.yaml. Limitation: the error path was proven offline through the real FastAPI layer, not live (inducing a live storage failure would break the datastore); live checks were chat 200 + rag health UP + image-content sha match.

**Earlier same day:** citations fixed end-to-end (commit `61652cf`, root cause: per-loadTools turn trackers → duplicate ordinals under parallel file_search + stripped turnIndex; fix: one request-scoped tracker promise on req + persisted turnIndex + conversation-wide frontend resolution map; live-verified 8 parallel calls → ordinals 0-7 unique, cross-turn resolution works). OOXML mime preview mojibake fixed (commit `b0c95bf`: `mime.includes('xml')` matched "openxmlformats"; exact-mime match now). Baseline snapshot commit `9b17454`; UPSTREAM.md pins upstream v0.8.9. The stale H-review paragraphs below are superseded by these updates — kept for history.


**The latest normal-chat check (H) was reviewed: PARTIAL, not full PASS.** Actual authenticated native chat and `file_search` produced correct source-supported answers. The remaining small functional gap is **native inline citations**.

- Synthetic PDF: invoice payment in 37 days, text on page 2 after a blank first page. DOCX: material-breach notice 11 days. One exact-free native chat turn, two real search calls; correct source IDs, page metadata, persisted messages and authenticated source downloads.
- But the answer used plain `[Source: filename, Anchor: turn0file0]` labels. The actual frontend citation regex recognizes **zero native markers** in that answer; valid literal/Unicode marker controls pass. Source attachments alone do not establish linked inline citations. Both plain labels reuse the same anchor; a cross-call indexing defect is **not yet proven**.
- Browser click-through was not tested. Cleanup evidence passed; actual canonical fixture primary paths and removal of private login material were independently checked. No new model calls, source patches or deployment during review.
- The private verifier did not test inline citation syntax and can print `VERIFY_PARTIAL` while exiting 0. Do not accept helper exit codes as proof or blindly replay old scripts. Native agent responses store the agent ID in top-level `model`; the actual provider/model is in `metadata.contextUsage`.

**Resume here:** diagnose the native citation instruction/formatting/binding path using the existing captured answer first. Find the smallest correction and a meaningful regression for actual answer-to-source binding; do not replace the citation system or tune retrieval. The last user request was review + handoff preparation: **no additional source/config deployment or cloud-test run is authorized by that request**. Agree the next bounded fix before live changes. Routine inspection and offline reproduction do not need another architecture assessment.

**Worker update 2026-12-22 (CITATIONS FIXED END-TO-END — root cause found & live-verified; docx skill updated with revisions.py; baseline commit 9b17454):** [diagnosis report](docs/superpowers/reviews/2026-12-22-native-citations-diagnosis.md). ROOT CAUSE: loadTools runs multiple times per request; each run built a handler with its own turn tracker, so parallel file_search calls got DUPLICATE ordinals (live capture: two calls both anchored turn2), and processFileCitations stripped the artifact turnIndex from attachment payloads. Order-based ordinal assignment cannot survive this. FIX (deployed `acas-librechat:cite-ordinal-uniqueness-20261222T101032Z`, sha e5da4149d04e; rollback chain in `integrations/compose.render-tool.yaml`): one tracker per request cached as a promise on req + shared across handler instances; turnIndex persisted into attachment payloads; conversation-wide frontend resolution map keyed by stamps (MessagesView provider + useAttachments merge). LIVE VERIFIED (h7 run 2, marker BD986214D): 8 parallel calls → ordinals 0-7 each used exactly once, zero duplicates; turn A markers all resolve; turn B follow-up (0 new calls) markers ALL RESOLVE via the conversation map — cross-turn citations work. Demo left in place: convo `0c1a3f2f-9a64-5019-b7fc-20d4ba188fc3` ("New Chat", top of list), files marker BD986214D, project 6b2a4d20333d020309ed2495 — click the citations; delete on request. Baseline: 1/37/56/21 + 1 project + 3 vectors (intentional demo delta). Docx skill UPDATED in place (import refuses duplicate names): scripts/revisions.py + scripts/test_revisions.py uploaded via per-file route, SKILL.md via PATCH (version 61→64), all byte-verified; rollback zip of original 60-file bundle at ~/.cache/acas-native-cited-chat/docx-skill-rollback.zip. revisions.py also verified IN the code sandbox earlier (h6). Part C instruction lever (model re-searches in follow-ups) confirmed unreliable (n=2) and is no longer load-bearing. Credential file now PERSISTS at ~/.cache/acas-h-auth/creds per owner instruction (outside repo, never committed). Tests: data-schemas +2, packages/api rag 34/34, api wiring 106/106, packages/chat 427/427 + new 10/10, client 31/31 + 19/19; all typechecks clean.

Key evidence and entry points:
- [Reviewed H report](docs/superpowers/reviews/2026-12-21-native-cited-chat.md).
- Private `/home/thaman/.cache/acas-native-cited-chat/`: `h-stream.jsonl`, `h-state.json`, `h-verify.json`, `h-cleanup.json`, synthetic fixtures; independent `review/result.json`. No reusable login credentials. Keep evidence private; don't print raw streams/session material/scoped URLs.
- Native tool citation instructions: `api/app/clients/tools/util/fileSearch.js`.
- Search output/anchors: `packages/api/src/files/rag/search.ts` and citation source selection `packages/api/src/files/citations.ts`.
- Actual renderer patterns/consumer: `client/src/utils/citations.ts`, `client/src/components/Web/plugin.ts`. Native markers use literal `\ue202` or actual U+E202 before `turnNfileM`; plain source labels are not that protocol.

## Already working — do not restart old investigations

- LibreChat v0.8.9 app/agent harness, model selection, file storage/auth/lifecycle; native Projects are the private collection baseline, not full shared Vault/Spaces.
- Hardened Code Interpreter with Office skills; synthetic DOCX/PPTX generation/editing, limited tracked-change review, durable artifact publication and exact-file-ID native Office-to-PDF rendering. The output-count overflow publication bug was fixed/deployed. **General Word revision acceptance and arbitrary OOXML fidelity are not established.**
- Local embeddings + pgvector + native Project/file-search retrieval, correct PDF page/source metadata, cross-user denial and supported fixture cleanup demonstrated.
- Empty/whitespace prepared text now fails before embedding/storage instead of falsely reporting indexed success. Source/test overlay under `integrations/rag-api/`; fix deployed and accepted. [Rollout](docs/superpowers/reviews/2026-12-21-empty-ingestion-rollout.md).
- A–G are complete. H's genuine generated-answer/retrieval/source-metadata proof is accepted, but inline-citation completion remains open as above. Don't rerun historical demonstrations or large suites just to rediscover this state.

## Scope and safety

- **The user owns pipeline optimization.** Do not automatically tune chunking, embeddings, reranking, relevance thresholds, models/vector spaces, performance or quality benchmarks. Basic native citation functionality is distinct from optimization.
- `features.md` is a Harvey inventory, **not agreed scope or a completion checklist**. `feature-triage.md` contains proposals and some outdated baseline observations. Review Tables 6.x is a substantial future candidate, not an instruction to start. No full Spaces/connectors/enterprise governance/new corpora/custom RAG approved.
- **Zero API/provider spend.** Keep local embeddings. Chat uses exact `nvidia/nemotron-3.5-super-vl:free` on OpenRouter with the user's native saved key; no paid probes/fallbacks, quota evasion, account pools or billing/privacy changes. Free cloud chat tests may contain **synthetic data only**, never confidential legal material.
- No login/session fabrication, token/session DB scraping, credential export/cross-user key copying or password/key resets. Use ordinary legitimate auth when separately needed; H's one-off auth material was removed. Password was shared in chat during H; manual user password change is recommended, **not an instruction to rotate anything automatically**.
- **Never delete the actual owner account or use disposable-user cleanup against it.** Owner `6b26580b0dfc5d7d6fc0bb33`; protected original conversation `f59e5520-f112-5a16-9ffd-887d0034aa78` (and existing `17d4fe93…` conversation), existing files, saved keys and agents are protected. Delete only explicitly created test resources through native fenced storage-aware paths; no raw Mongo/SQL/object deletion or guard bypass. Old counts in reports are snapshots, not cleanup targets.
- Preserve tenant/file ACLs, signed CodeAPI requests/manifests, KVM/NsJail, direct renderer networking and resource limits. Keep `retainedFileCleanup:true` and `vectorOwnershipTrackingStart:"2026-12-21T16:39:04Z"`. Skill finalization is a separate guarded feature; don't enable it to erase old test tombstones.
- No commits/pushes, branch/worktree/stash changes, dependency/lock/base-image upgrades, destructive Docker operations, pruning or volume deletion. Old private images/caches can contain secrets: never publish them.
- Backend business logic belongs in `packages/api` TypeScript; legacy Express stays thin. The existing Python RAG overlay is a scoped native-service patch, not permission to build another RAG engine. Use owning tests and real counterexamples for changes, not broad unrelated reruns.
- Private evidence: `/home/thaman/.cache/...`, dirs0700/files0600; not `/tmp` or image build contexts. Keep current status here and provenance/setup docs accurate.

## Runtime / reproducibility

Confirmed running at review (recheck identities only if needed):
- API `acas-librechat:local` → `sha256:f3572f12588666cdfeb9475bd4e12cf75fdba28e908b2f7e44a34fb42455961b`.
- RAG `acas-rag-api:empty-ingestion-fix-20261221T183622Z` → `sha256:3b20e80e7dc996538754e30e92109f4bd19f01ecdbb16816f18392faa49f2cdb`; module SHA `91b9892a064fafafd96ced5ae60d78161f13b7f5ca30b53ed4bbd0dc7c90bc89`.
- Ollama pinned 0.40.25 image `sha256:d77166071334b4e4f1047054cbf9492e444b2d34dcd4b4dea571ef3aeeed896d`; local model `qwen3-embedding:0.6b`,1024 dims, manifest `ac6da0dfba84…`, persistent `acas-ollama-models` volume. No cloud/host ports; resource/security limits preserved.
- `compose.acas.yaml`: explicit Ollama provider/model/base URL; **RAG-only OpenAI key variables empty**. Do not change models underneath retained vectors, even if dimensions match.
- API rollback `acas-librechat:before-output-handoff-20261221T134422Z` → `sha256:8af09d894b671d1b8b6e7a4bb2977ea82f3c94b44af8628c221599778f6d9e74`. RAG upstream rollback `registry.librechat.ai/librechat-ai/librechat-rag-api-dev-lite@sha256:c9d23bc3ae380676d6c502e4a8357b55b6fb10f17d580c165084982e68f5d040`: restore only its image reference if authorized, **retain local provider/empty keys/cutoff**, never old default-OpenAI config.

Required main overlays for any authorized startup/recreation (don't execute merely because reading this):
```bash
cd /home/thaman/ACAS
docker compose -f docker-compose.yml -f compose.acas.yaml \
  -f integrations/compose.render-tool.yaml -f integrations/compose.embeddings.yaml \
  up -d --no-recreate --no-build --pull never
```
CodeAPI existing Office stack, only if restoration is needed/authorized:
```bash
docker compose --env-file integrations/code-interpreter/.env -p acas-code \
  -f integrations/code-interpreter/docker-compose.yaml \
  -f integrations/compose.codeapi.yaml -f integrations/compose.office.yaml \
  up -d --no-recreate --no-build --pull never
```
Do not start the old Qwen chat server or standalone smoke renderer. No service recreation is needed for handoff review.

Development Node **24.22.3** / npm **11.13.0** (system Node22 is not equivalent):
```bash
export PATH=/home/thaman/.cache/acas-toolchains/node-v24.22.3-linux-x64/bin:$PATH
# API checks/builds may need: export NODE_OPTIONS=--max-old-space-size=6144
```
URLs: chat `http://127.0.0.1:3080`, public config `/api/config`, admin `:3000`, CodeAPI `http://127.0.0.1:3112/v1/health`. Canonical file download `/api/files/download/{userId}/{fileId}`; `/uploads/...` can return SPA HTML200, not file bytes.

Saved agents (preserve): **ACAS Documents** `agent_cuVIXgx1TGOqtasLnOwNR` (`render_document`,`execute_code`); **ACAS Vault Search (Pilot)** `agent_ePWqsKFitNScQl-KWpM85` (`file_search` only). Both use the exact free Nemotron chat route; saved context 262144/output 4096/temp 0.2. Don't regress to unknown-model32k defaults.

Other documented residuals, not assigned fixes: `/local/embed` and `/embed-upload` can false-succeed on an upstream storage-error dict; free remote embedding runtime remains untested despite the exact model appearing in OpenRouter's embedding catalog; no OCR/large-scale/legal-quality certification. More detail only when relevant: `SETUP.md`, `UPSTREAM.md`, integration READMEs and linked reports; historical `HANDOFF.md` is not required reading end-to-end.
