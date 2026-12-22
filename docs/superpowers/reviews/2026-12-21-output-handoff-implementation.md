# Output handoff implementation report — Assignment B Tasks 1–2

Date: 2026-12-21. Workhorse session; **no independent reviewer available** — self-review only against
private pre-edit copies (`/home/thaman/.cache/acas-output-handoff-patch/pre-*`, mode 0600). Source
patch and tests verified; **coordinator review PASS (appended below); user has now authorized [Assignment C](../plans/2026-12-21-output-handoff-rollout.md), not yet executed**.

## Changed paths → behavior

- `packages/api/src/files/code/preflight.ts:164` — **only production change, one condition**:
  `if (configuredCountExceeded || inspectionCountExceeded)` →
  `if (inspectionCountExceeded || (configuredCountExceeded && inspectionActive))`.
  Configured-count truncation alone no longer marks the retained (admitted) prefix as download
  fallbacks when inspection is off; those entries now run through the existing bounded preparation
  loop. Hard-count overflow still independently triggers the all-fallback branch; active-inspection
  overflow still throws fail-closed before persistence; collector, truncation cap, inherited-file
  handling, byte budgets, transport-failure accounting and exact-ID rendering are unchanged. No new
  helper, flag, setting or dependency; no caller/renderer/schema/config change.
- `packages/api/src/files/code/preflight.spec.ts:90` — renamed overflow test →
  `prepares retained outputs after configured count truncation` (asserts 2 retained IDs, 2 prepares
  with `inspectContent:false`, prepared buffers, no `downloadFallback`); `:107` new parameterized
  admission control (limits 0 and 2 over `[inherited, kept-0, inherited, kept-1, overflow]`:
  inherited consume no slots, overflow never prepared). All existing guard tests untouched.
- `packages/api/src/files/code/process.spec.ts:997` — new real-boundary regression
  `publishes final same-name outputs after configured count truncation` in the existing
  MongoMemoryServer/filesystem harness: JSZip-built DOCX pair (older 1 `w:del`, final 0, same
  accepted text, differing bytes), real `preflightCodeOutputBatch` (fileLimit 2, 3 entries),
  real `processCodeOutput`, real `methods.getCodeGeneratedFiles`, real `buildDocumentRenderContext`.
- `api/server/controllers/__tests__/tools.callTool.contentFilter.spec.js:726` — **deviation from the
  plan's file list, reported for coordinator review**: one legacy consumer test encoded the
  superseded contract (`prepare` never called on default-off count overflow). Verified
  patch-introduced, not baseline: with the pre-edit `preflight.ts` rebuilt into `dist`, that suite
  passed 23/23 (log `baseline-legacy-calltool.log`); with the fix it failed 1 test. Updated to the
  approved contract (retained file prepared within byte budgets, overflow never prepared,
  `downloadFallback` not true) — assertions strengthened, not weakened. No production/caller change.

## RED (before production change; pinned Node v24.22.3/npm 11.13.0, `NODE_OPTIONS=--max-old-space-size=6144`)

```
cd packages/api && npm run test:ci -- --runTestsByPath src/files/code/preflight.spec.ts src/files/code/process.spec.ts \
  --testNamePattern='prepares retained outputs after configured count truncation|publishes final same-name outputs after configured count truncation' \
  --maxWorkers=2 --coverage=false
```
Exit 1. Tests: 2 failed, 40 skipped, 42 total. Actual assertion failures (log `red.log`):
- `prepares retained outputs after configured count truncation`: `Expected number of calls: 2 / Received number of calls: 0` (prepare never called).
- `publishes final same-name outputs after configured count truncation`: `toMatchObject({file_id: Any<String>})` received the fallback object `{conversationId, expiresAt, filename, filepath: "fallback"}` — no durable ID. Both are assertion failures, not import/runtime/Mongo errors.

## GREEN and checks (after the one-line change; same toolchain)

| Command (from `packages/api` unless noted) | Result |
| --- | --- |
| owning specs `preflight.spec.ts` + `process.spec.ts` | exit 0; **42 passed / 42 total**, 0 skipped (log `green-owning.log`; verbose names in `green-owning-verbose.log`) |
| connected: + `snapshot/publication/render/harvest/harvest.lifecycle` specs | exit 0; **7 suites, 156 passed / 156 total** (`green-connected-final.log`) |
| `npm run typecheck` and `../../node_modules/.bin/tsc --noEmit` | exit 0, no diagnostics (`typecheck.log`, `tsc-final.log`) |
| root `npm run build:api` | exit 0 (local ignored `dist` only) |
| legacy `api/`: `Files/Code/preflight.spec.js`, `Files/Code/process.spec.js`, `agents/__tests__/callbacks.spec.js`, `__tests__/tools.callTool.contentFilter.spec.js` | exit 0; **4 suites, 256 passed / 256 total** (`green-legacy-final2.log`) |
| `sort-imports:check`, `prettier --check`, `eslint --pass-on-unpruned-suppressions` on all 4 changed files | all exit 0 (scoped sorter run on `process.spec.ts` only; prettier --write touched only patch-added lines, verified by diff vs pre-edit copies) |

All logs mode 0600 under `/home/thaman/.cache/acas-output-handoff-patch/`.

## Boundary result (all assertions of the new regression pass; booleans, no scoped IDs)

- Final Word and JSON outputs: durable string `file_id` present = **true**; fallback `expiresAt` absent = **true**.
- Final Word ID ≠ older same-name Word ID = **true**; prepare called exactly 2× (overflow scratch never prepared) = **true**.
- Reloaded bytes: older = old fixture bytes, final = final fixture bytes, JSON = supplied JSON — all exact-equal = **true**; stored revision counts older 1 / final 0 = **true**; total File rows = 3, scratch-sourced rows = 0 = **true**.
- Owner/tenant-scoped `getCodeGeneratedFiles` hydrated all 3 referenced IDs = **true**; render context contains **both** same-name Word IDs incl. the final ID = **true**; older record not rewritten, no newest-auto-selection = **true**.

## Limitations

- Admitted-prefix ordering unchanged and still order-dependent; files beyond the configured cap get no attachment (as before). Retained batches above the hard count (10) still degrade to all-fallback; transport/storage failures can still fall back per-entry.
- No proof of any model's eventual choice, no general Word revision-acceptance fix, no live model/browser/Lighthouse validation, no deployment, no commits/pushes. The historical Qwen failure and Nemotron diagnostic reports are preserved unchanged.
- Toolchain restored privately to `/home/thaman/.cache/acas-toolchains/node-v24.22.3-linux-x64` (sha256 verified against official `SHASUMS256.txt`; npm pinned to 11.13.0 inside that prefix only). System Node untouched.
- The legacy callTool spec update (4th changed file) is the one deviation from the plan's file list; evidence and reasoning above. Coordinator acceptance is recorded below.

## Coordinator review — 2026-12-21

**Verdict: no blocking findings; source patch approved for a controlled rollout. The user has now authorized the bounded Assignment C rollout; it has not occurred yet.**

- Compared all4 changed source/spec files against private pre-edit snapshots. Production diff is exactly the approved condition; the processor spec only gains imports/the regression, and existing security/budget guards remain unchanged.
- **Legacy-spec deviation accepted:** its old expectation required the exact behavior being fixed. The updated test checks retained preparation and absence of count-induced fallback; active-policy rejection tests remain intact. No caller production logic changed.
- Fresh coordinator runs on Node24.22.3/npm11.13.0: **7 TS suites/156 tests + 4 legacy suites/256 tests = 412 passed, 0 skipped**; API typecheck exit0. Inspected original RED/baseline logs. Checked the local compiled bundle also contains the new guard (bundler inlines the hard-count comparison).
- Reviewed production-source SHA256: `552a09e0c96f3d336d2349c8fc9a6a248511445e43a5c6bcdbaf2869e2b2680c`. Private current-file fingerprints/results and fresh logs: `/home/thaman/.cache/acas-output-handoff-patch/coordinator-review/`.
- Remaining ordering/cap/fallback/model-choice/Word-acceptance limits above are **not new blockers for this patch** and do not justify expanding it. This closes the proved configured-overflow publication defect in source, not all document-output reliability.
- Next step is an authorized app-image rebuild and controlled API recreation, preserving rollback and existing data/isolation—not another legal benchmark. No deployment instructions were executed here.

Review limits: worker lint/format/build evidence inspected, not independently repeated; no live model/browser/Lighthouse check or external legal/security audit. Coordinator review is separate from workhorse self-review, not a certification.
