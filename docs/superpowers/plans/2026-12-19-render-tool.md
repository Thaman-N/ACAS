# Native Document Rendering Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Update this plan and HANDOFF.md after each verified chunk. User authorized inline implementation; do not request approval again for routine steps.

**Goal:** ACAS Documents converts an authorized published DOCX/PPTX into a durable downloadable PDF using Gotenberg, without manual file transfers.

**Architecture:** Native request-aware tool; TypeScript orchestration in packages/api, thin Express wiring, fixed internal renderer destination, existing file ACL/storage/retention/publication. No new MCP server or file store.

**Tech Stack:** Existing LibreChat v0.8.9 workspace/Jest/TypeScript, native tool registration, fetch/FormData, Gotenberg 9.16.0.

**Spec:** `docs/superpowers/plans/2026-12-19-render-tool-design.md` (user-approved direction).

**Current verification checkpoint (2026-12-20): reviewed fixes deployed and verified.** All three original findings and renderer lint are resolved with permanent RED→GREEN cases, fully green owning API/Express suites, API typecheck/build/lint, Lighthouse and fresh Qwen positive/other-user-negative acceptance. Separately authorized retained-reader checks passed for current and both supported rollback images; the existing cleanup flag is now enabled and the fixture was erased through the supported guarded operator CLI. No upgrade or guard bypass was needed. See `integrations/RENDER-REVIEW.md` for results, clean-image audit and shared-snapshot retention limits.

## Approved review-fix pass — 2026-12-20

User explicitly approved fixing the three findings and renderer lint; Qwen is running again. This section is the implementation ledger for that bounded follow-up, not new product scope.

**Design/ruling:** reuse the existing code-environment resolver, RUN_CODE cache and per-agent registry; require trusted code availability and the executing agent's render selection in the TS factory. Gate initialization and deferred execution too. Use the existing direct dispatcher for renderer fetch. Keep asynchronous host-artifact publication and say created/queued, not already published. Waiting on or replacing publication would broaden this fix unnecessarily. Existing `v1` uncommitted import remains in place; no worktree/commits/pushes or key changes.

- [x] Admission RED→GREEN: add the three reproduced disabled-capability cases to existing `api/server/services/__tests__/ToolService.spec.js`; cover missing code availability/selection in existing `render.spec.ts`. Modify `ToolService.js` wiring, `tools/definitions.ts`, and `tools/render.ts`; forward trusted availability/selection through `handleTools.js`. Preserve genuine registry authority, No-workspace denial and role checks; render-only agents must enable existing Run Code instead of silently using a fallback route.
- [x] Transport RED→GREEN: one real HTTP/global-proxy counterexample in existing `handleTools.rolePermissions.test.js`, then inject existing `getDirectDispatcher` at the adapter. No new dependency/connector.
- [x] Publication RED→GREEN: add the reproduced factory→callback persistence-failure case to existing callback suite, update the old success assertion in `render.spec.ts`, then use truthful created/queued text and description. Keep metadata-only host artifacts and real session routing.
- [x] Lint/verification: remove redundant already-validated filename sanitization, retain explicit C0/DEL validation with narrowly explained lint exception, unnest failure selection, scoped import/format checks; API typecheck/build and full owning API/Express suites. Keep the unrelated upstream skills failure visible. Run Lighthouse against a separate test server, build/recreate only local app API with existing overlays, then fresh Qwen agent→PDF attachment→authenticated download→inspection acceptance. Update HANDOFF/review/provenance with actual results and limits.

**Final evidence:** focused package 140/140 + Express 255/255 pass; full final packages/api 958 suites/27,096 tests and Express 310 suites/7,372 tests pass (upstream skips documented), API typecheck/build/lint/format/import checks green, Lighthouse LCP2,388ms below4,500. New genuine Qwen USER chats pass DOCX same-turn inspection, next-turn exact-hash/PNG and PPTX durable attachments/authenticated downloads; second USER denial gives no renderer request/attachment. Source image built/deployed; no commits/pushes.

**Ruling: test-fixture maintenance** — pin only the older skill fixture's actual filesystem mtime and update the reviewed capability inventory; the prior upstream-only failure is not suppressed and now passes. No skills production behavior changed.

**Ruling: build-context privacy** — old local image demonstrably included a private interpreter env and uploads. Exclude separate deployments/runtime data/nested env/test sessions in `.dockerignore`; new unmounted image audit verifies absence and blank root env. Old local image retained privately, not pruned/pushed; no keys rotated. Current image is `8af09d894b67`.

**Ruling: retained-file cleanup** — normal fixture erasure initially hit upstream's explicit `fileConfig.retainedFileCleanup` default-off guard. User authorized the compatibility audit and rollout: all actual/supported rollback readers passed, the existing flag is enabled, and the remaining fixture user/agent/three files were erased through the supported operator CLI with the app offline. Original data was independently verified unchanged. Shared CodeAPI snapshot objects keep their existing retention policy; do not force-delete them. New replica/rollback versions require another reader audit. No application code upgrade was needed.

**Final review: self-review (no subagent tool).** Compared the narrow production diff against saved pre-fix sources and traced initialization, deferred execution, trusted factory admission, direct transport and asynchronous publication. New counterexamples first failed, then passed; actual normal-user Qwen acceptance independently checked downloaded bytes/history/code access and other-user denial. No fresh second reviewer was available. This is not broad production/fidelity or retained-file erasure sign-off.

### User-authorized retained-file cleanup rollout — 2026-12-20

User said to check and proceed. Scope is the existing config setting plus ordinary owner-authenticated cleanup; no storage/authorization code rewrite or forced deletion.

- [x] Audit current API and both supported rollback images using actual compiled readers against an isolated MongoDB: retained code/search hydration, owner/tenant/thread isolation and deletion/provision fencing all PASS. Admin panel delegates to app API; no other application container directly connects to MongoDB.
- [x] Read-only preflight: one original user intact, 25 original file records, three fixture artifacts, zero expired file records. Save private before-state and verify normal secondaries-first/snapshot-safe deletion semantics.
- [x] Existing targeted reader/storage/failure regressions: 308 storage/operations/code-delete/sweep +280 file/fileStorage tests PASS. Enabled only `fileConfig.retainedFileCleanup`; shipped schema/compose validation and API reload passed. No vector ownership cutoff, original-user data, keys, application code/image or sandbox/network policy changed.
- [x] Reboot erased temporary owner credentials/evidence. Existing `config/delete-user.js` operator workflow completed for the uniquely verified fixture USER, with the app actually stopped before confirming offline coordination. Same storage-aware cascade/guards; no direct DB deletion. CLI exit0; app restored. Independent post-check: user/files/agent0, three local primary files gone, original account/25 file-record projections/two Office hashes unchanged; app/CodeAPI/model/internal renderer HTTP200. Durable private evidence `/home/thaman/.cache/acas-cleanup-rollout` (0700). Shared CodeAPI snapshots keep existing retention. Final docs include future reader re-audit requirement.

## Constraints

- Continue on v1, preserve existing uncommitted imported baseline; no commits/pushes without user approval.
- Reuse existing security/storage services, never grant storage access by guessing paths or file IDs.
- Model supplies published file_id only; origin, identity, retention and artifact ownership are server-controlled.
- No direct network access added to the code sandbox; no broad HTTP endpoint or arbitrary URLs.
- Reuse existing dependencies. Business logic must not accumulate in legacy CJS wiring.
- Source tests are not runtime proof; building CodeAPI images does not rebuild LibreChat.

## Review focus

- Cross-tenant denial must happen before owner/agent shortcuts; preserve legacy owner/agent ACL behavior.
- File stream limits must be enforced on actual bytes, not just metadata/content-length; close on cancellation.
- Unauthorized/unsupported input never reaches renderer; fixed origin, no redirects or ambient proxy forwarding.
- A saved PDF is not yet a delivered attachment; failure/reload/cancellation need correct ownership and cleanup.
- The next code tool must receive usable file bytes, not a nonexistent path on the renderer host.

### Task 1 — shared authorized-file boundary (TDD)

Files: `packages/api/src/files/access.ts`, `access.spec.ts`, `api/server/middleware/accessResources/fileAccess.js` and its existing tests; existing file exports.

- [x] Inspect existing access tests/callers; add tests for shared `canAccessFile` taking user/file minimal values plus injected existing agent ACL dependencies.
- [x] Observe RED (7 new failures / 3 original passes), then implement same tenant-first/owner/agent behavior as existing download middleware. Ownerless/failed ACL remain denied; missing-file/auth response contracts unchanged.
- [x] Route download middleware through helper rather than duplicate a second ACL for rendering.
- [x] Focused access suite 10/10 and existing Mongo-backed middleware suite 18/18 pass; packages/api builds and typechecks with Node heap 6144 MiB. Original default 4 GiB checker heap OOM was environmental, not a TypeScript diagnostic. Full workspace suites remain final Task 6, not claimed here.

### Task 2 — bounded conversion service (TDD)

New: `packages/api/src/tools/render.ts`, `render.spec.ts`; export through `tools/index.ts`.

- [x] Add tests for `convertOfficeDocument` accepting fixed trusted config, authorized input stream/filename/type and injected transport/signal; PDF Buffer output only after validation.
- [x] RED (missing module)→GREEN: DOCX/PPTX MIME/extension and ZIP signature, bounded actual input/output bytes using existing storage/url byte-limit transform, whole-operation timeout, abort/stream closure, redirects forbidden, fixed endpoint and multipart `files`. Caller config is required; 60s/20MiB defaults belong to Task 4 schema.
- [x] 27 converter tests pass, including a REAL local HTTP multipart upload/chunked PDF response; malformed/oversize input, invalid/truncated PDF, lying Content-Length, transport/server errors, config-origin validation, stalled input/output and caller cancellation. Conversion+access suites total 37 passes; application TypeScript check passes with 6144 MiB heap.
- [x] Stable sanitized result union, no raw exceptions/bytes in model-facing errors, no added HTTP library. The converter accepts an ALREADY-authorized stream; missing-file/text-only/ACL checks at the tool orchestration/storage boundary remain Tasks 3–4, not falsely claimed here.

### Task 3 — reuse verified host file-authoring publication before registration (TDD)

**Ruling (source discovery):** Reuse `writeSandboxFile` and the existing `HOST_FILE_AUTHORING_ARTIFACT_KEY` path instead of creating a second file publication implementation. The writer already preserves arbitrary Buffer bytes (new all-256-byte PDF test PASS before production changes) and returns GENUINE authenticated CodeAPI session/file refs. Existing callbacks recognize this host artifact and apply their normal preflight/retention/publication pipeline. This is not a fake CodeAPI session or passing PDF bytes through model context. Cost: rendering requires the already-installed CodeAPI and RUN_CODE permission; native tool must participate in SDK code-session routing so subsequent code calls see the output.

Inspect: `api/server/controllers/agents/callbacks.js:createToolEndCallback`, existing callback tests, `packages/api/src/files/code/publication.ts`, `api/server/services/Files/process.js`, `strategies.js`, existing run-file binding/publication helpers.

No new storage/artifact helper file should be created. Extend orchestration/tests in `packages/api/src/tools/render.ts` / `render.spec.ts`; wire existing `api/server/services/Files/Code/process.js:writeSandboxFile` through the trusted native factory. Actual callback test file is `api/server/controllers/agents/__tests__/callbacks.spec.js`.

- [x] Prove binary writer capability without changing encoding: all 256 byte values round-trip through the server-generated request payload. Existing callbacks already cover host artifact publication and owned delivery.
- [x] Add cancellation-forwarding regression RED→GREEN; writer now accepts optional signal and forwards it to authenticated Axios /exec call. Full existing Code process + artifact callback suites: 230/230 pass. Production encoding/ownership unchanged; only JSDoc widened to document existing Buffer support and cancellation wired.
- [x] Add orchestration tests RED→GREEN: authorized-open callback → bounded convert → unique server path → genuine CodeAPI write → metadata-only host artifact. 13 orchestration tests pass, including unavailable input, conversion failure, partial/unconfirmed output, exception sanitation and cancellation during write. Package render/access suites now 50/50 pass. Actual backend ACL/storage callback still must be wired in Task 4; do not mistake injection tests for live authorization.
- [x] Inject only trusted current code-session context/identity; derive unique safe output path server-side. Preserve endpoint size/MIME/content filters, retention and publication by using the existing host artifact path. Native factory derives the random `/mnt/data/rendered-*.pdf` name, reads only SDK-injected `toolCall` session fields, and injects `writeSandboxFile` through the existing custom loader; no model path/URL/session input.
- [x] Existing publication/process suites cover storage failure, canceled run, duplicate/replayed callback, ambiguous publication failure, and attempt-owned cleanup; committed objects are not deleted by failed retries (`publication.spec.ts`, `process.spec.ts`). New factory tests also cover storage exception/cancellation sanitation. No new cleanup implementation was needed because existing host-artifact callbacks already own it.
- [ ] Include authenticated download and history/reload metadata; return actual published file_id/path to model, not bytes/base64. Authenticated download and persisted message attachment history/reload metadata now pass live; tool text returns the sandbox path only, while the durable LibreChat file_id is delivered asynchronously in the attachment event/persisted record (not in tool-return text). Do not claim the durable file_id is model text.
- [x] Prove attachment is discoverable/primed by existing CodeAPI on next turn. Same-turn inspection needs an explicit integration test and must not be silently assumed. Live passed: next-turn conversation `41f9e2b7-040d-5b7a-9032-6562f3c102a8` read the PDF and produced PNG; same-turn conversation `53c3f47d-771a-5df2-bcc6-97c06d5fb253` ran `render_document` then `bash_tool` successfully.

### Task 4 — tool configuration, discovery and trusted request wiring (TDD)

Known seams: `api/app/clients/tools/util/handleTools.js` customConstructors; `api/app/clients/tools/manifest.json`; `manifest.js`; `api/server/services/ToolService.js`; `packages/api/src/tools/definitions.ts`; `packages/data-provider/src/config.ts`. Follow opt-in `github_compare` pattern without copying its GitHub-specific SDK implementation.

- [x] Pure `renderSchema.ts` + spec: strict published-file_id-only arguments, JSON Schema using existing Zod4-aware toToolParameters helper, opt-in registry/catalog filtering. 5 tests pass. Tools.render_document added to shared enum.
- [x] RUN_CODE permission mapping and code-file/session routing (agents/tools.ts, agents/run.ts), including exclusion from speculative eager execution; existing regression suites pass. Do not add render_document to the skill-only FILE_AUTHORING_TOOL_NAMES set.
- [x] Create actual native tool factory using these definitions, server-derived unique output names and available authorized file identifiers in context; do not expect model to invent opaque IDs. `createDocumentRenderTool` plus `buildDocumentRenderContext`; initialization injects only authorized attached/tool-resource DOCX/PPTX IDs into dynamic tool context.
- [x] Native factory receives trusted request identity and injected file/transport/publication functions. Registered through `handleTools.js` `customConstructors.render_document`; request-scoped (no global singleton); catalog helpers remain in `renderSchema.ts` without heavy runtime imports.
- [x] Add `documentRendering` config: disabled by default, fixed HTTP(S) origin; 60s/20MiB defaults bounded by validation (timeout ceiling 300s, bytes ceiling 20MiB). Reject credentials/path/query/fragment and unknown fields. RED→GREEN new 16 config cases; full config.spec.ts 650/650 pass. Config source changed; data-provider dist must be rebuilt before application typecheck/factory tests consume the new type.
- [x] Add discovery/manifest/registry/request tests: disabled means hidden AND non-executable; enabled/selectable by intended agent; role/file checks remain enforced at execution. Added manifest `agentsOnly` entry, config-gated definitions/catalog, `ToolService` registry wiring, `PluginController`/admin catalog filtering; tests cover hidden/non-executable, enabled agent catalog, assistants exclusion, legacy registry authority, and RUN_CODE denial. 276 package tests + 262 API wiring tests pass across final affected suites.
- [x] Add no new frontend component; use existing tool picker and attachment UI.

### Task 5 — reproducible application deployment

New optional `integrations/compose.render-tool.yaml`; existing `librechat.acas.yaml` configuration and docs. Update prior source-provenance statement when application source is modified.

- [x] Build application from root upstream Dockerfile (single final stage `node`) with local image name; preserve pinned overlay as rollback. Built successfully as `acas-librechat:local` after fixing AppService propagation of `documentRendering`; pinned baseline digest remains in `compose.acas.yaml` for rollback.
- [x] Attach application API to renderer's internal network overlay, with stable renderer DNS origin; no smoke-IP configuration. `integrations/compose.render-tool.yaml` keeps renderer unpublished/non-root, `cap_drop: ALL`, `no-new-privileges`, isolated internal `render_net`, and changes no other service or CodeAPI hardening. Deployed and verified live; only API joins `render_net`.
- [x] Validate merged Compose and config without exposing .env secrets. `docker compose ... config --quiet` passed for baseline and render overlay; in-memory invariant comparison passed (local API image override, baseline digest preserved, only API joins `render_net`, renderer unpublished, other services byte-identical). `librechat.acas.yaml` parsed/validated with `documentRendering` enabled. Build failure/rollback behavior documented; local image built and API recreated successfully.
- [x] Document startup/rollback using office overlay for CodeAPI; never down -v, rotate keys or prune working images (`integrations/README.md`, `SETUP.md`).

### Task 6 — final integration / runtime acceptance

- [x] Run affected and whole relevant backend workspace suites, all three changed TS workspace typechecks, and real isolated Lighthouse including a deliberate regression control. Results: full data-provider/data-schemas pass; all original Express/API suites pass after correcting the stale preview mock; packages/api has one isolated upstream-identical time-dependent skills-test failure. Lighthouse normal/control/normal behaves PASS/LCP-FAIL/PASS without budget changes. Detailed commands/counts and a temporary duplicate-suite count caveat are in `integrations/RENDER-REVIEW.md`. The later authorized fix pass above reran the owning suites fully green; this earlier review result remains historical, not a production-wide sign-off.
- [x] Agent calls render_document on published synthetic DOCX; actual PDF attachment persists and authenticated bytes are independently validated; next-turn code reads it and produces/inspects page PNGs. Live conversation `41f9e2b7-040d-5b7a-9032-6562f3c102a8`: attachment 14973 bytes, 1 A4 page, expected text/table, PNG inspected; next-turn bash_tool read PDF and generated PNG; same-turn also passed in `53c3f47d-771a-5df2-bcc6-97c06d5fb253`.
- [x] Repeat with existing PPTX fixture; no automatic retry of mutating tool on persistent errors. Independently check PDF content/pages and visual outputs. Live conversation `bc4ea0d9-b9c2-5a3a-a7a7-972e7be8a950`: 25805 bytes, 2 pages 720x405, titles/text/shapes preserved, both PNG pages inspected.
- [ ] Negative integration checks: wrong owner/tenant, disabled feature, invalid IDs/formats, unavailable renderer, oversized input/output, cancellation/publication failure. No sensitive exceptions or public file links. Live passed invalid file_id (`dc8a2247-6cc8-5ad7-8306-3fdff3f26eb7`) and unsupported text file (`97f30a98-7903-5ed9-a0f4-810aa17cf5d3`): sanitized unavailable, no attachment, no renderer call. Other negative cases remain covered by unit/wiring suites rather than all live-tested.
- [x] Self-review (no subagent tool available), update HANDOFF/SETUP/SMOKE-RESULTS/UPSTREAM and this checklist with actual evidence. Independent boundary verification now documented in `integrations/RENDER-REVIEW.md`; actual service-path tests are distinguished from prior live-agent acceptance.
- [x] Resolve independent review findings: execute-code capability/context/selection admission, existing direct dispatcher, honest queued-publication text and clean renderer lint. Fixes deployed and new Qwen acceptance passed; original counterexamples are permanent green regressions. Separate retained-file erasure rollout remains open above.

## Current checkpoint

- [x] Inspected native request factories, owner/tenant/agent file ACL, strategy-based download, image upload helper (not appropriate for PDFs), code-output publication, and native artifact callback.
- [x] Recorded non-automatic native-file attachment finding and deployment requirements in design above.
- [x] Installed pinned application workspace dependencies with temporary Node 24.22.3 / npm 11.13.0 under `/tmp/acas-node24` (system Node untouched). Host Node22/npm9 wrongly reported vendored dependency lock mismatch; exact packageManager toolchain makes `npm ci --ignore-scripts` succeed (3021 packages). No lockfile regeneration or dependency upgrades.
- [x] Built data-provider, data-schemas and packages/api. Task 1 code/tests implemented and verified; touched only `files/access.ts`, its spec, and legacy `fileAccess.js` plus docs so far. Native tool not yet registered/deployed.
- [x] Task 2 converter core implemented/exported and verified (27 converter tests, 10 access tests, 18 legacy middleware tests, application typecheck green). Not a registered tool yet; no live application deployment changes.
- [x] Task 3 seam discovery/proof: existing host file-authoring publication is reusable, Buffer writer preservation test passes, cancellation-forwarding regression fixed; 230 existing backend tests pass. Changes also include Code/process.js + its spec. No new storage helper/callback branch needed.
- [x] Task 3 orchestration implemented and unit-tested (13 new cases). Post-write cancellation regression RED→GREEN; no success artifact after cancellation, no automatic retry. Genuine writer/binary storage path reused; no new callback/storage helpers.
- [x] Task 4 config schema implemented and tested: 650 config tests pass; deployment config now enables documentRendering at the stable renderer DNS origin (see Task 5 source preparation).
- [x] Authorized opener now implemented/tested in render.ts (12 new tests): tenant/owner/agent ACL before storage IO; unsupported text/OpenAI-backed original sources fail closed; safe basename/MIME validation. Actual getFiles/strategy functions must still be injected by native factory.
- [x] Task 4 enum, role mapping, session/eager routing and pure schema/catalog helpers complete. Data-provider rebuilt. Latest checkpoint 193 affected package tests pass across six suites; application typecheck GREEN (6144 MiB heap). Fixed only missing fixture names in schema tests; no type errors ignored.
- [x] Task 4 native factory/backend DI and registration complete: `createDocumentRenderTool` wired through `handleTools.js` with req user identity, `getFiles`, shared ACL deps, strategy download stream, `resolveDownloadPath`, fixed fetch, and `writeSandboxFile` with trusted CodeExecutionContext/session fields. Config-gated definitions/manifest/registry/catalog connected through `definitions.ts`, `registry/definitions.ts`, `ToolService.js`, `PluginController.js`, `available.ts`, `admin/catalog.ts`, `start/tools.js`; initialization adds authorized DOCX/PPTX IDs to dynamic tool context. data-schemas `AppConfig.documentRendering` type added and built.
- [x] Task 4 verification: final affected packages/api suites 276 pass / 7 suites (render, renderSchema, definitions, rolePermissions, files/access, agents/tools, run-codeTools); final API wiring suites 262 pass / 5 suites (PluginController, handleTools, handleTools rolePermissions, ToolService, start/tools); package typecheck GREEN (6144 MiB heap); packages/api build GREEN after explicit isolated declaration annotations; data-schemas build GREEN. No lockfile changed.
- [x] Task 5 source preparation: `integrations/compose.render-tool.yaml` + `librechat.acas.yaml` documentRendering enabled with `http://renderer:3000`; merged Compose/config validation and rollback docs complete.
- [x] Deployed locally and live acceptance passed: fixed missing `AppService` runtime propagation of `documentRendering`, rebuilt data-schemas/API/application image, recreated API with render overlay, started CodeAPI with office overlay, updated ACAS Documents agent tools via existing API, and verified live DOCX/PPTX rendering, authenticated downloads, persistence/history, same-turn and next-turn CodeAPI access, plus invalid-ID/unsupported-format negatives. Live evidence in HANDOFF/SMOKE-RESULTS. Docker access now works via `sg docker -c ...` or a fresh login shell.
- [x] Reader/rollback compatibility audit, approved retained-file cleanup configuration and supported operator fixture erasure complete; no upgrade needed. Renderer findings, deployment and fresh Qwen acceptance remain complete; do not redo fundamentals or converter spikes. Qwen and restored runtime are healthy. See current review for shared-cache retention limits, future reader audits and old-image privacy caution.

Latest logs: `/tmp/acas-render-tool-final-package-suite.log`, `/tmp/acas-render-tool-final-api-suite.log`, `/tmp/acas-render-tool-final-data-schemas-suite.log`, `/tmp/acas-render-tool-typecheck-task4.log`, `/tmp/acas-render-tool-data-schemas-build.log`, `/tmp/acas-render-tool-api-build-task4.log`, `/tmp/acas-render-tool-docker-build.log`. Local image `acas-librechat:local` is deployed with `integrations/compose.render-tool.yaml`; CodeAPI is up with `compose.office.yaml`; chat/codeapi/model HTTP 200. No commits/pushes.

## Reproducible local verification commands

```bash
export PATH="/tmp/acas-node24/node_modules/.bin:$PATH"
# In packages/api:
npx --no-install jest src/files/access.spec.ts --runInBand --coverage=false
NODE_OPTIONS=--max-old-space-size=6144 npm run typecheck
# From repo root, then api:
npm run build:api
cd api && npx --no-install jest server/middleware/accessResources/fileAccess.spec.js --runInBand --coverage=false
```

Scratch logs `/tmp/acas-render-tool-{install,prereq-build,access-baseline,access-red,access-green,api-build,middleware,typecheck}.log`. Temporary runtimes/logs may disappear; reinstall the exact versions if needed. Local application image was rebuilt and deployed. Last health check: chat/codeapi/model HTTP 200; live evidence under `/tmp/acas-live-*` and `/tmp/acas-live-results/`.
