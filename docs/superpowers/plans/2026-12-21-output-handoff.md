# Output Handoff Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task, with test-driven-development for the patch. Track steps below. Execute inline on the assigned workhorse; return the diff and evidence for coordinator review.

**Goal:** Stop configured-count truncation from unnecessarily making admitted code outputs temporary, so the final Word/JSON files in the observed NDA case can receive durable IDs.

**Architecture:** Change only the overflow decision in `preflightCodeOutputBatch`. Keep the collector, existing preparation/persistence services and exact-ID renderer unchanged. No guarantee is added for files outside the admitted prefix.

**Tech Stack:** Existing TypeScript/Jest, JSZip, MongoMemoryServer and local filesystem test harness. Node24.22.3 / npm11.13.0.

**Spec:** [Investigation and approved coordinator contract](../reviews/2026-12-21-output-handoff-investigation.md#approved-narrow-contract). User approved the narrowed design on2026-12-21; implementation begins when this plan is assigned. No deployment is authorized.

## Global constraints

- Stay on dirty `v1`. No commits/pushes, stash/worktree operations, dependency/lock changes or repository-wide formatting. Several target files are **untracked baseline**: `git diff` alone will miss changes.
- Only production file permitted: `packages/api/src/files/code/preflight.ts`. No caller, renderer, schema, configuration, agent/skill, storage or networking changes. Stop and explain if another production file seems necessary.
- No live inference, credentials, login/account manipulation, benchmark reruns, image rebuilds/redeployments, volume deletion or cleanup-guard changes. Preserve the actual user's files/thread.
- Private evidence: `/home/thaman/.cache/acas-output-handoff-patch/`, directories0700/files0600. Do not copy credentials/scoped handles into reports.
- A private pinned toolchain restore is allowed; changing system Node/system-global packages or running repository `npm install`/`npm ci` is not. No dependency repair as a side task. Set the pinned PATH and `NODE_OPTIONS=--max-old-space-size=6144` in each new tool shell; exports do not persist across calls.

## Review focus

1. Configured overflow must still truncate at the existing count, excluding inherited entries: Task1 unit assertions.
2. Hard-count overflow and active-inspection rejection must remain unchanged: Task1 existing guard tests.
3. Byte exhaustion/failed-transport accounting must not cause extra downloads: Task1 existing budget tests.
4. Two same-name versions must keep distinct IDs and immutable bytes; Word and JSON must both persist: Task1 real publication regression.
5. Stored final IDs must survive owner/tenant-scoped hydration and enter the existing render context: Task1 hydration assertions. This is not a test of an LLM's eventual choice.

## Task1 — fix the decision and prove the publication boundary

**Files:**
- Modify: `packages/api/src/files/code/preflight.ts` — overflow decision only.
- Test: `packages/api/src/files/code/preflight.spec.ts` — count behavior/controls.
- Test: `packages/api/src/files/code/process.spec.ts` — existing `Generated file snapshots` Mongo/filesystem harness; reuse `emit`, `reload`, `primingFile`, `req`, `deps`, `methods`.

**Interfaces:** Keep `preflightCodeOutputBatch(input: PreflightCodeOutputBatchInput): Promise<PreparedCodeOutputEntry[]>` unchanged. Use the real `processCodeOutput`, `methods.getCodeGeneratedFiles(conversationId, fileIds, { userId, tenantId })` and `buildDocumentRenderContext(files)`; do not mock their outcomes.

- [x] **Establish the runtime and pre-edit baseline.** Host currently has Node22.22.1/npm9.2.0. Restore the official Linux x64 Node24.22.3 archive into `/home/thaman/.cache/acas-toolchains/node-v24.22.3-linux-x64`, verifying it against the matching official `SHASUMS256.txt`. Put its `bin` first in PATH; ensure `node --version` is `v24.22.3` and `npm --version` is `11.13.0`. If needed, install that pinned npm only within the private toolchain prefix. If either version cannot be obtained, report BLOCKED rather than substituting. Save private pre-edit copies of the three target files for a precise before/after diff.

- [x] **Write the unit RED.** Rename the existing `uses explicit URL fallbacks for default-off count overflow without downloading` test to `prepares retained outputs after configured count truncation`. Use its existing artifact3 / `fileLimit:2` / safe4-byte prepared buffers. Assert exactly2 results with IDs `file-0,file-1`, exactly2 prepares with `inspectContent:false`, prepared buffers equal `safe`, and neither entry has `downloadFallback:true`. No third attachment/prepare.

- [x] **Add compact admission controls.** One parameterized test for limits0 and2 over `[inherited, kept-0, inherited, kept-1, overflow]`: expect respectively0 or2 entries/prepares; inherited files consume no slots and overflow is never prepared. Leave the existing hard-count12 fallback, active-policy overflow, byte-exhaustion and failed-transport tests unchanged.

- [x] **Write the boundary RED:** `publishes final same-name outputs after configured count truncation`, inside the existing processor harness.
  1. Create two small valid DOCX buffers using installed JSZip: `[Content_Types].xml`, `_rels/.rels`, `word/document.xml`. Older main XML has1 `w:del`; final has0. They may have the same accepted text; their bytes must differ. No dependency on ignored `evals/nda/artifacts` or private caches.
  2. Publish older bytes with existing `emit(oldBytes, 'old-turn', 'nda-03-accepted.docx', 100)`; retain that ID.
  3. Call real `preflightCodeOutputBatch` imported from `./preflight`, inspection off, `fileLimit:2`, per-file4096/aggregate8192 bytes. Artifact session `same-live-session`; entries in order: `{id:'same-live-object',name:'nda-03-accepted.docx'}`, `{id:'review-output',name:'nda-03-review.json'}`, `{id:'scratch-output',name:'accepted_unpacked/word/document.xml'}`. `prepare` supplies final DOCX and `Buffer.from('{"complete":true}')` from a local map, bounded by `maxBytes`; throw if scratch is requested.
  4. Feed returned entries into real `processCodeOutput` with the existing `req/deps`, `messageId:'final-turn'`, `toolCallId:'tool-final-turn'`, `conversationId:'conversation-a'`, `freshClaimAfter:200`. Forward each entry's `preparedBuffer`, `downloadFallback`, `sessionId`, file ID/name exactly as callbacks do.
  5. Assert final Word and JSON have durable string IDs and no fallback expiry; final Word ID differs from older Word ID. Using `reload`, assert old stored bytes equal `oldBytes`, new stored bytes equal `finalBytes`, JSON bytes equal the supplied JSON; no scratch row. Assert the fixture XML revision counts0/1 explicitly.
  6. Hydrate the three referenced IDs via real `methods.getCodeGeneratedFiles` with `userId:user`, `tenantId:req.user.tenantId`. Expect all3 records. Pass Word records through `primingFile` into real `buildDocumentRenderContext` imported from `~/tools/render`: both Word IDs appear with the same filename, including the final ID. Do not auto-select newest or rewrite the older record.

- [x] **Run both regressions before changing production code.** From `packages/api` with the pinned PATH:
  ```bash
  export NODE_OPTIONS=--max-old-space-size=6144
  npm run test:ci -- --runTestsByPath src/files/code/preflight.spec.ts src/files/code/process.spec.ts --testNamePattern='prepares retained outputs after configured count truncation|publishes final same-name outputs after configured count truncation' --maxWorkers=2 --coverage=false
  ```
  Expected: both fail because configured overflow forces fallbacks (no prepared buffers/durable final IDs). An import/runtime/Mongo startup error is **not** the required RED; fix/report the environment, not the assertion.

- [x] **Apply the smallest production change.** Configured-count overflow should trigger the overflow branch only when `inspectionActive` is true; `inspectionCountExceeded` must still independently trigger that branch. Keep the existing active-policy throw, hard-count default-off fallback return, bounded preparation loop and all collector logic unchanged. No new helper/flag/configuration is needed.

- [x] **Run the two complete owning specs GREEN**, without the name filter:
  ```bash
  npm run test:ci -- --runTestsByPath src/files/code/preflight.spec.ts src/files/code/process.spec.ts --maxWorkers=2 --coverage=false
  ```
  Expected: both new regressions and every unchanged guard pass. Record actual test counts, not predicted numbers.

## Task2 — verify callers and hand back an auditable result

**Files:** No further production files. Update this checklist, `NEXT.md`, `HANDOFF.md`; create `docs/superpowers/reviews/2026-12-21-output-handoff-implementation.md`.

- [x] **Run connected TS suites and typecheck** from `packages/api` (same Node/PATH/options):
  ```bash
  npm run test:ci -- --runTestsByPath src/files/code/preflight.spec.ts src/files/code/process.spec.ts src/files/code/snapshot.spec.ts src/files/code/publication.spec.ts src/tools/render.spec.ts src/agents/harvest.spec.ts src/agents/harvest.lifecycle.spec.ts --maxWorkers=2 --coverage=false
  npm run typecheck
  ```
- [x] **Build the API workspace, then test legacy consumers against that build.** DONE with one reported deviation: `api/server/controllers/__tests__/tools.callTool.contentFilter.spec.js:726` encoded the superseded default-off overflow contract (verified patch-introduced via pre-edit rebuild, baseline 23/23 pass); updated to the approved contract. See the implementation report. This updates local ignored `dist`, not Docker/running services. From repository root:
  ```bash
  npm run build:api
  cd api
  npm run test:ci -- --runTestsByPath server/services/Files/Code/preflight.spec.js server/services/Files/Code/process.spec.js server/controllers/agents/__tests__/callbacks.spec.js server/controllers/__tests__/tools.callTool.contentFilter.spec.js --maxWorkers=2 --coverage=false
  ```
  All four call paths were traced: foreground callback, direct-tool controller, background harvest and singleton snapshot adapter. Do not add duplicate mocked-caller tests that cannot exercise the changed TS function.
- [x] **Check only changed TS files** from repository root:
  ```bash
  FILES=(packages/api/src/files/code/preflight.ts packages/api/src/files/code/preflight.spec.ts packages/api/src/files/code/process.spec.ts)
  npm run sort-imports:check -- "${FILES[@]}"
  ./node_modules/.bin/prettier --check "${FILES[@]}"
  ./node_modules/.bin/eslint "${FILES[@]}" --pass-on-unpruned-suppressions
  ```
  Fix only patch-introduced issues. If a check fails on baseline, distinguish it with the pre-edit snapshots; don't rewrite unrelated code or weaken checks.
- [x] **Self-review the exact diff using private pre-edit copies**, including untracked files. Verify the only production behavior changed is the configured-overflow/default-off decision. Preserve existing content-policy all-or-nothing behavior, count/byte bounds, error accounting and exact-ID lookup. No independent reviewer is available in this worker session; say so.
- [x] **Write a specific report, target≤50 lines plus commands:** DELIVERED at `docs/superpowers/reviews/2026-12-21-output-handoff-implementation.md`.
  - Changed `path:line` → behavior; exact production-condition change.
  - RED command, both failing test names and their actual assertion failures.
  - GREEN/check commands, actual suite/test/skip counts and exit statuses; attach private log paths when useful.
  - Boundary result: old/new IDs distinct, exact old/new/JSON bytes preserved, final ID owner/tenant-hydrated and present in render context, scratch omitted. Report booleans/counts, not secret/scoped IDs.
  - Limitations: admitted-prefix ordering unchanged; configured retained batches above hard count still fallback; transport/storage failures can still fallback; no proof of model choice/general Word acceptance. No live/browser/Lighthouse validation or deployment performed. Do not claim production completion.
- [x] **Update status and stop.** DONE: source patch/tests verified; deployment still pending coordinator review; NEXT.md/HANDOFF.md updated. Mark source patch/tests complete only if verified, deployment still pending coordinator review. Map to the bounded features2.5/9.2 reliability work, not a finished new product module. Preserve the historical Qwen failure and Nemotron diagnostic reports.

## Stop conditions

Stop with the precise blocker if toolchain/dependencies cannot run, the real boundary test contradicts the diagnosis, a security guard must change, another production file is needed, or a non-baseline owning test/typecheck failure remains. No retries with weaker assertions, extra overflow links, increased limits, forced-newest selection, live model calls or unrelated acceptance-helper fixes.

**Plan self-review:** approved contract mapped to Task1 assertions; callers/verification mapped to Task2. Existing guard suites are reused. No signatures/exports change, no new dependencies/settings, no deployment. Coordinator self-review only; no independent planning reviewer available.
