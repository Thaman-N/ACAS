# Native renderer independent verification — 2026-12-20

## Current status — three findings fixed, deployed and live-tested

User authorized the fix pass after the original review below. All three reported gaps and the renderer lint issues are resolved. This is verification of the native renderer, not a production security/fidelity certification. The separate retained-file cleanup rollout is now complete after compatible-reader verification; no version upgrade was needed.

**Later workflow check:** the three-NDA evaluation in [`evals/nda/RESULTS.md`](../evals/nda/RESULTS.md) found a separate final-artifact version/readiness gap (an older same-name snapshot selected despite a correct-looking PDF) and an imported acceptance-helper/sandbox mismatch. Those are not silently fixed or covered by the three resolved findings below. No product source changed during that evaluation.

### Implemented fixes

- Initialization and deferred execution now classify rendering under execute-code capability admission. Definitions require the admitted code environment. The TypeScript factory fails closed without trusted code availability, current agent render selection, enabled configuration and genuine registry authority. Existing RUN_CODE checks, workspace decisions and authenticated session routing remain in charge. **Run Code must be selected on a rendering agent.**
- Renderer fetch explicitly uses existing `getDirectDispatcher()`. A permanent test invokes the actual adapter/native tool over real HTTP with a recording default proxy: the document reaches the renderer origin, the proxy sees zero connections, and a valid host artifact returns. This same test first failed with one proxy connection.
- Native tool text/description now say the PDF was created in the sandbox and queued for publication, not already delivered. A permanent actual-factory→actual-callback test injects persistence failure and confirms no attachment or false published-success promise. No replacement publication/storage lifecycle was added.
- Renderer formatting/imports/lint are clean. Redundant sanitization after strict filename validation was removed; C0/DEL rejection is unchanged, with one narrowly explained regex lint exception. Cancellation/timeout priority is preserved without a nested ternary.
- Two existing test fixtures were corrected: the capability inventory now accounts for rendering's reviewed map entry, and the skills pagination fixture explicitly sets its intended older SKILL.md mtime. No production skills logic changed, and the former upstream date-dependent failure is now fixed rather than skipped.

### Final checks after fixes

| Check | Final result |
| --- | --- |
| Full packages/api non-integration CI lane | PASS: 958 suites / 27,096 tests; 3 suites / 70 tests skipped |
| Full legacy Express/API CI lane | PASS: 310 suites / 7,372 tests; 2 suites / 18 tests skipped; no temporary duplicate suites |
| packages/api typecheck, scoped ESLint/Prettier/import checks, API build | All PASS |
| Lighthouse against isolated real server/Mongo + fresh production client | PASS: median LCP 2,388 ms / 4,500 limit, CLS 0.0123 / 0.1, TBT 185 ms / 500; earlier negative control still documented below |
| Fresh Qwen DOCX chat | Exactly `render_document` then `bash_tool` in the same turn; real PDF attachment, authenticated download, actual pdfinfo/pdftotext verification |
| Fresh Qwen next turn, no reattachment | `bash_tool` reads the same PDF; SHA-256 matches independent host download, creates a real published PNG, which was downloaded and visually inspected |
| Fresh Qwen PPTX chat | Exactly one `render_document`; durable PDF attachment and authenticated download; independent 2-page/text checks pass |
| Fresh second-user Qwen denial | Another ordinary USER gets HTTP 403 downloading the first user's PDF; native render call on their DOCX returns sanitized unavailable, no attachment, and no increase in actual renderer request logs |

Both disposable accounts used normal registration/login and had USER, not ADMIN, role. Positive prompts did not supply opaque file IDs: Qwen selected the correct published IDs from authorized attachment context. No failed rendering/write was automatically retried. A negative-check setup request initially used an unrecognized browser User-Agent and was rejected by existing middleware; only the helper's User-Agent was corrected, not the policy.

Actual new downloaded PDFs (hashes are snapshots):
- DOCX: 14,973 bytes, 1 A4 page, SHA-256 `8676a3c4bec0962be53cd94b0cc54d018f2295e5040fbeb39826e6ac75342cca`.
- PPTX: 25,805 bytes, 2 16:9 pages, SHA-256 `f3c03cf928220071d8f555097c8f5d51b9e4ff9ba84cee477170d6984a4c23b0`.

Private fresh evidence: `/tmp/acas-render-fixes/` (0700), including final suite/typecheck/lint logs, image build/audit, normal authenticated chat/SSE/history snapshots, the two PDFs and inspected PNG, and the live access-denial proof. Nothing in this document contains credentials or opaque CodeAPI handles.

### Additional build-safety fix

Inspecting the old local image without runtime mounts found `integrations/code-interpreter/.env` and uploaded files baked into it. `.dockerignore` now excludes separate integration deployments, runtime uploads/images/logs/skill data, nested .env files and browser test-session state. The rebuilt image was independently run without mounts/network: private integration env and test-session files are absent, uploads/skill are empty, and `/app/.env` is the intentional empty placeholder.

Built/deployed `acas-librechat:local`, image `sha256:8af09d894b671d1b8b6e7a4bb2977ea82f3c94b44af8628c221599778f6d9e74`; only the API was recreated with the existing renderer overlay. CodeAPI/renderer hardening and keys were unchanged. Subsequent changes were test-fixture metadata only, not runtime code. Previous local image retained for rollback (tag in private `previous-image.txt`). **Older local images/cache may still contain credentials: keep them private and do not push/share them.** No evidence of prior publishing was found; no keys were rotated and no existing images/volumes pruned.

### Retained-file cleanup rollout — compatible readers verified; fixture erased

The initial owner-account DELETE returned HTTP500 **`Retained file cleanup requires upgraded readers`** because upstream's existing `fileConfig.retainedFileCleanup` defaults false. Guard/default source matched pinned upstream; this was not introduced by rendering. User subsequently authorized the audit and appropriate action. **No version/code upgrade was required.**

Actual compiled readers in all supported targets passed the same isolated-Mongo behavior checks, not merely export/version inspection:
- Current local app image `sha256:8af09d894b671d1b8b6e7a4bb2977ea82f3c94b44af8628c221599778f6d9e74`.
- Private pre-fix rollback `acas-librechat:before-render-fixes-20261220T114338Z` (`sha256:5258c93738c40ce3aaa0e652d7f7d55e0c6ec524809037eca4f753cdde6f5e5e`). Keep this older image private.
- Pinned stock v0.8.9 rollback `sha256:4a3967a47031c1fdba8302a6a341be7671101e40b617f7934ba25aac69fcea2b`.

Checks covered marker-only code attachment/generated-file/deferred hydration and search-file hydration with `embedded:false`; wrong owner, tenant, conversation and absent file IDs; and deletion/provision claim fencing including retained deletion state. API is the only deployed application directly reading MongoDB; admin panel delegates to its HTTP API, while RAG receives requests from the app. Existing targeted storage/operations/code-delete/sweep regressions passed **308 tests**; file/fileStorage regressions passed **280 tests**. No new application behavior or dependency was introduced.

`librechat.acas.yaml` now explicitly enables **`fileConfig.retainedFileCleanup: true`**. Shipped config-schema and merged-compose validation passed, and API was reloaded. Before activation there were zero expired file records, so activation did not unexpectedly schedule old original-user files for deletion. No vector ownership cutoff, keys, storage/auth rules, application image or sandbox/network policy changed. **Audit any additional replica or different rollback image before using it with this setting enabled.**

A reboot erased the `/tmp` credentials/evidence before the remaining owner could be deleted. The optional CodeAPI observer had stopped before issuing DELETE because two legitimate references were agent-scoped, not user-scoped; this was a probe assumption, not another compatibility defect. After reboot, target identity/ownership, all three physical files and zero expired records were verified again. Cleanup used the existing, deployed-source-identical **`config/delete-user.js` operator tool**, not a fabricated login or direct database deletion. The app was actually stopped before confirming the tool's offline coordination requirement; it ran the same storage-aware fenced erasure cascade and then exited0 with its success confirmation. The app was restored afterward. No original-user credentials were used or changed.

Independent post-checks:
- Fixture user, file records and owned agent: **0 remaining**.
- All three primary files physically absent; fixture upload directory has no files.
- Original user intact; all **25 original file records** match the saved pre-delete fields; original DOCX/PPTX SHA-256 values unchanged.
- App, CodeAPI, model and internal renderer health all HTTP200. One-off cleanup container removed; old standalone smoke renderer remains stopped.

**Retention limit:** `execute_code_snapshot` receipts intentionally do not delete shared live CodeAPI paths; those caches follow the existing service retention policy. This is verified application-account/primary-file cleanup, not immediate forensic purging of every sandbox/cache/backup copy or production erasure certification. No forced cache deletion was attempted.

New durable private evidence: `/home/thaman/.cache/acas-cleanup-rollout/` (directory0700/files0600): before/after DB projections, operator driver/log/result, primary-path assertions and final verification JSON. Earlier `/tmp` raw logs/sessions disappeared at reboot; their recorded test/reader results above predate that reboot. No credentials or scoped CodeAPI handles are included here.

No commits, pushes, dependency upgrades, lock regeneration, replacement harness or custom RAG. Arbitrary-document fidelity and production load remain outside this verification.

## Original review record (before fixes)

At review time the functional path worked, but three focused counterexamples found missing guarantees. The original review below assumes single-user self-hosting and records the evidence before the subsequent fix pass. Its source/test failures and pending-fix wording are historical, superseded by the current status above. That review changed only the preview-test mock to forward the real shared `canAccessFile` helper.

### 1. Must fix: the code-execution deployment switch does not gate rendering

Locations: `api/server/services/ToolService.js:179–184, 925–935, 1727–1737, 2193–2212, 2435–2448`.

- **What this is:** rendering writes its PDF through authenticated CodeAPI execution, so it must respect the existing execute-code deployment capability as well as the RUN_CODE role grant.
- **Problem:** `render_document` is absent from `toolCapabilityGates`, both initialization capability filters, and execution's code-tool admission logic. With only `capabilities: ['tools']`, `documentRendering.enabled: true` and an agent selecting `execute_code` + `render_document`, initialization still advertises/constructs rendering. A registered deferred render is also loaded when code execution is disabled. The final shared loader does check RUN_CODE; this is a deployment-capability bypass, NOT evidence of a file-ACL or RUN_CODE-role bypass.
- **Evidence:** three new focused assertions, reusing the existing ToolService fixtures, fail on real exported loader functions: definition-only initialization, legacy initialization, and deferred execution. The deferred result contains `render_document` instead of no loaded tools. These temporary probes were moved outside the repository, not left as duplicate suites.
- **Smallest fix:** include rendering in the existing execute-code capability/admission rules at initialization AND execution, preserving request-cached role checks, selected-tool/registry authority and trusted execution routing. Do not merely hide its catalog entry.
- **If skipped:** an operator cannot rely on disabling code execution to stop this CodeAPI-dependent tool.

### 2. Should fix before confidential documents: renderer transport is not explicitly direct

Location: `api/app/clients/tools/util/handleTools.js:212`.

- **What this is:** the internal renderer must receive documents directly, without an ambient HTTP proxy.
- **Problem:** the adapter passes bare global `fetch`. In Node 24, setting `NODE_USE_ENV_PROXY=1` lets proxy environment variables change that transport, even though the destination URL is fixed.
- **Evidence:** a separate Node 24.22.3 process ran the actual built converter with the exact adapter fetch wrapper, a synthetic ZIP marker and a loopback-only recording proxy. Conversion completed, and the proxy received the document marker. The explicit assertion that the proxy must not see it failed. No real user document, credentials or external proxy was used. The running application has no `NODE_USE_ENV_PROXY`/`NODE_OPTIONS` override; this does NOT establish a present document leak in this deployment.
- **Smallest fix:** use existing `getDirectDispatcher()` from `packages/api/src/utils/proxy.ts` for renderer fetches. No new dependency or proxy framework is needed.
- **If skipped:** enabling the standard Node proxy mode can route confidential Office bytes outside the intended renderer connection.

### 3. Should fix: the tool claims publication before LibreChat persistence succeeds

Locations: `packages/api/src/tools/render.ts:337–340`; `api/server/controllers/agents/callbacks.js:75–93, 1053–1120`.

- **What this is:** storing a PDF in CodeAPI and publishing a durable LibreChat attachment are different steps.
- **Problem:** tool text says “published it as a downloadable attachment” after the first step. The callback can subsequently fail to persist it, return `null` and emit no attachment, without correcting that tool text.
- **Evidence:** one focused test invokes the actual native factory, feeds its real ToolMessage/artifact into the actual attachment callback, and injects a storage-service failure. Persistence is attempted once; attachment promises resolve to `[null]`; no SSE attachment is written; the output still claims successful publication. The assertion against that false success fails. Only the external storage/conversion/writer seams are substituted in this counterexample; the factory and callback are not mocked.
- **Smallest fix:** do not describe an attachment as published before confirmation. With the current asynchronous pipeline, report conversion/sandbox creation and queued attachment publication honestly; if confirmed durable delivery is required in tool text, obtain that confirmation through the existing publication pipeline rather than a second storage lifecycle.
- **If skipped:** users/models can be told a download exists when persistence actually failed.

## Checks actually run

Existing suites were reused, not thousands of new tests added. New targeted experiments cover the missing boundaries above and two real document flows. Counts below include upstream tests and skips; a large count is not a security verdict.

| Check | Result |
| --- | --- |
| Entire data-provider Jest workspace | PASS: 84 suites, 3,285 tests |
| Entire data-schemas Jest workspace | PASS: 168 suites, 5,939 tests; 4 suites / 86 tests skipped |
| Entire packages/api upstream non-integration CI lane | 957 suites / 27,090 tests pass; 1 test fails; 3 suites / 70 tests skipped (baseline issue below) |
| Entire legacy Express/API Jest lane, first run | 309 suites / 7,353 tests pass; 13 preview tests fail from stale mock; 2 suites / 18 tests skipped |
| Preview + existing Mongo-backed file-access suites after correcting the mock | PASS: 33 tests, real shared ACL helper forwarded (no allow-all authorization mock) |
| Entire legacy Express/API lane after mock correction | PASS: all 310 original suites / 7,366 tests; 2 suites / 18 tests skipped (raw-run count note below) |
| Typechecks in packages/api, data-provider, data-schemas | All PASS, exact Node 24.22.3/npm 11.13.0; API uses 6,144 MiB heap |
| Fresh production frontend/shared-client/chat builds | PASS; used for isolated Lighthouse run |
| Lighthouse, real isolated server + disposable Mongo, 250 ms per query, 3 cold navigations | PASS; initial median LCP 1,892 ms, CLS 0.0133, TBT 124 ms |
| Lighthouse deliberate 16-serial-read negative control | Correctly FAILS specifically LCP: 5,629 ms > 4,500 ms; not a startup/login failure |
| Lighthouse normal rerun after negative control | PASS; median LCP 1,823 ms, CLS 0.0126, TBT 124 ms (limits 4,500 / 0.1 / 500) |
| Live native factory → real DB/local storage → real Gotenberg → signed CodeAPI write + authenticated byte readback | PASS for existing DOCX and PPTX fixtures, one conversion/write each |
| Live different-user native calls using real DB/agent ACL dependencies | Denied for BOTH fixtures before any original stream, renderer request or writer call |
| Downloaded runtime PDF parsing/text/page assertions and visual page inspection | PASS: Word table on 1 A4 page; presentation titles/shapes/arrows on 2 16:9 pages, no visible clipping |
| Actual unauthenticated CodeAPI exec, LibreChat download and preview requests | All denied with HTTP 401 |
| Docker merged Compose + running renderer containment | PASS: non-root, no ports/mounts/privileged flag, ALL capabilities dropped, no-new-privileges, 1 GiB / 128 PID limits, internal network contains only app + renderer |
| Focused ESLint on render.ts/renderSchema.ts/access.ts and changed preview spec | FAIL: 5 pre-existing issues in new render.ts (2 formatting, 2 control-regex lint errors, 1 nested ternary); other checked files clean |

The final Express run's raw summary is 311 suites / 7,421 tests passed: Jest also collected a 55-test temporary snapshot of the existing callback suite before the new persistence-failure case was inserted into it. Those are duplicate existing tests, NOT new coverage; counts in the table subtract that snapshot. The snapshot is removed from the repository. The new targeted persistence assertion was run separately and fails as described in finding 3.

### Baseline failure, not attributed to rendering

`packages/api/src/skills/__tests__/deployment.test.ts`, test `waits to return older deployment rows until the DB page boundary advances`, fails both in the full lane and in isolation. It expected `['db-visible']`, received `['analysis-kit', 'db-visible']`.

Both that test AND `src/skills/deployment.ts` were downloaded from pinned upstream `d4e85d2205c78413ee27d631d7e3b7313556f21d` and compared byte-for-byte: identical. The test creates a deployment directory with the current filesystem mtime, while DB fixtures use fixed December 1–3, 2026 dates; implementation sorts on that mtime. This is an existing time-dependent test assumption, not grounds to change renderer code or hide the failed test. No unrelated skills code was changed.

### Runtime evidence / scope limits

New runtime PDFs:
- DOCX: 14,973 bytes; SHA-256 `2aae9a2d5fa91cbc1702541dd17be593b0fbc3e7567e88b82b3f3afda616c0f5`.
- PPTX: 25,805 bytes; SHA-256 `50fc8f9ac11717d4bae0daf7e2e5e2dcd2e7815dfb969379bcf8ba0579b7c65a`.

Hashes are snapshots, not deterministic-rendering guarantees. Independently parsed with host `pdfinfo`/`pdftotext`; all 3 generated page PNGs actually inspected. These new checks prove the service/factory/CodeAPI path, NOT a new Qwen-driven chat, durable LibreChat attachment or browser download: the local model at port 8081 is currently off and the old private login session was lost across reboot. Prior model-facing positive acceptance remains recorded in `SMOKE-RESULTS.md`/`HANDOFF.md`. No accounts, ACLs, application database records or keys were changed by the runtime service probe; its small CodeAPI artifacts follow existing retention. Cross-tenant, cancellation, redirect, stalled/oversize streams and publication cleanup also ran in the existing suites, but were not all reproduced against live services.

Docker now works directly. Only existing stopped renderer/CodeAPI containers were started, with `--no-recreate --no-build --pull never`; no source deployment, image replacement, volume deletion or key rotation. Old standalone `acas-render-test-renderer-1` was already stopped after reboot and remains stopped. Renderer and most upstream CodeAPI containers have no automatic restart policy, explaining their stopped state after reboot; use the documented full overlays to restore them. This review does not add restart policy or a new deployment feature.

## Reproduction / temporary evidence

Private scratch directory: `/tmp/acas-render-review/` (0700). It contains suite/typecheck logs, the two actual PDFs/three PNGs, runtime assert script, proxy assert script, temporary copies of the existing loader/callback fixtures containing only the targeted new cases, and baseline/negative Lighthouse reports. Scratch disappears after reboot; the exact scenarios and verdict above are the durable record. No opaque CodeAPI handles, authentication tokens or raw private logs are copied here.

```bash
export PATH=/tmp/acas-node24/node_modules/.bin:$PATH
# From each owning workspace; upstream CI exclusions preserved for packages/api:
cd packages/api && npm run test:ci -- --maxWorkers=2 --coverage=false
# In api:
npm run test:ci -- --maxWorkers=2
# In packages/data-provider or packages/data-schemas:
npx --no-install jest --ci --runInBand --coverage=false
# In each changed TS workspace:
NODE_OPTIONS=--max-old-space-size=6144 npm run typecheck
# Repo root, after fresh frontend build; NOT the deployed port:
E2E_BASE_URL=http://127.0.0.1:3098 E2E_CHROMIUM_CHANNEL=chrome CHROME_PATH=/usr/bin/google-chrome npm run lighthouse:run
# Must fail the LCP assertion:
E2E_BASE_URL=http://127.0.0.1:3098 E2E_CHROMIUM_CHANNEL=chrome CHROME_PATH=/usr/bin/google-chrome npm run lighthouse:regression
# Rerun lighthouse:run afterward to restore normal reports.
```

Initial in-band large API runs were interrupted early and rerun with two workers so the existing 1 GiB worker-recycling policy applies; partial attempts are not final results. No dependency upgrades, lock regeneration, commits or pushes. Final production changes for findings 1–3 remain pending; do not equate functional acceptance or baseline suite success with a clean independent review.
