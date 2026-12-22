# Output handoff investigation — final-artifact/version selection (Assignment A)

Date: 2026-12-21. Scope: investigation only. No production behavior changed, nothing deployed, no
credentials accessed, no model benchmarks rerun. File IDs below are truncated (`prefix…suffix`);
byte hashes are the ones already published in `evals/nda/RESULTS.md`. No scoped handles, session
tokens, user IDs, or proxy path tokens are copied from the private evidence caches.

> **Current execution status:** the user approved the coordinator's narrowed contract on2026-12-21, not the original Option A verbatim. The [implementation plan](../plans/2026-12-21-output-handoff.md) is ready for assignment; no patch is implemented or deployed. The original investigation remains below for evidence.

## TL;DR

The wrong-version render was **not** a converter bug and **not** primarily an LLM mistake. It was a
deterministic publication-contract chain:

1. `preflightCodeOutputBatch` (`packages/api/src/files/code/preflight.ts`) degrades **every**
   retained entry of a tool-call batch to an expiring download fallback when the batch's file count
   exceeds the configured limit (agents default `fileLimit: 10`) — including the primary
   deliverables, not just the overflow.
2. Fallback attachments carry `file_id: null` and a 24 h expiring CodeAPI proxy URL, so they are
   **invisible** to cross-turn hydration (`getCodeGeneratedFiles`, anchored on thread file IDs) and
   to `buildDocumentRenderContext` (`packages/api/src/tools/render.ts`), which requires a valid
   `file_id`.
3. In the failed nda-03 run, the true final accepted DOCX was produced by a tool call that also
   emitted 17 unpacked intermediate files (19 total > 10), so it never received a durable file
   record. An earlier same-name durable snapshot — byte-identical to the redline, published from the
   *failed* `accept_changes.py` call — was the only selectable `nda-03-accepted.docx`. The model
   picked the only candidate with that name; the renderer correctly rendered the exact requested,
   authorized ID.

Smallest proposed fix: keep in-limit entries on the durable path when count overflows with
inspection inactive; degrade only the overflow entries. Details, risks, and a RED test sketch below.

## Event / version / publication timeline (all UTC 2026-12-20 unless noted)

Qwen fixture run, case nda-03 (evidence: `/home/thaman/.cache/acas-nda-eval/`, event stream
`nda-03-events.json`, message/file projections, `all-files-after-runs.json`):

| # | Time | Event | Publication outcome |
| --- | --- | --- | --- |
| 1 | 19:00:11 | User uploads `nda-03.docx` | Durable record, context `agents` |
| 2 | ~19:00:3x | Tool call unzips DOCX → 17 `unpacked/*` files | **17 > 10 → count overflow → all 10 retained entries degraded to fallback**: exactly 10 attachment events, all `/api/files/code/download/…`, `expiresAt` = created + 24 h, no durable records |
| 3 | ~19:00:47 | Tool call edits `unpacked/word/document.xml` (1 file) | Durable record |
| 4 | ~19:01:16 | Tool call writes redline (3 files) | Durable records incl. `nda-03-redline.docx` (`a609621d…f742`, sha `bf0b6241…9b01`) |
| 5 | ~19:01:18 | Tool call runs imported `accept_changes.py` — **fails** (traceback; needs in-sandbox LibreOffice) | Its artifact included `nda-03-accepted.docx`, a pre-acceptance byte-copy of the redline → **durable** record `a86dd00d…6565`, sha `bf0b6241…9b01` — **byte-identical to the redline, 1 pending `w:del`**. This stale same-name record is the trap. |
| 6 | ~19:02:0x | Tool call applies manual XML acceptance — **succeeds**: true final `nda-03-accepted.docx` (11109 bytes, sha `e0fe84a0…3f10`, 0 revisions) + `nda-03-review.json` + 17 `accepted_unpacked/*` files = 19 files | **19 > 10 → count overflow → all 10 retained entries (deliverables listed first) degraded to fallback**: expiring proxy attachments with `file_id: null`, no durable records; the remaining ~9 files got no attachment at all |
| 7 | 19:02:17 | Review turn ends | Final assistant message carries: durable redline, durable **stale** "accepted", and two expiring proxy links (review JSON + **true final** accepted) |
| 8 | 19:02:31 | Preview turn (separate user request, same conversation): "convert the published `nda-03-accepted.docx` from the previous turn… that accepted copy only" | Cross-turn hydration can only retrieve durable records (proxy attachments have no `file_id`); `conversation.files` = stale accepted, redline, one `document.xml`, original |
| 9 | 19:02:31 | Model thinks "The file_id for nda-03-accepted.docx is `a86dd00d…6565`" and calls `render_document` with it | `buildDocumentRenderContext` lists `- <file_id> (<basename>)` only — no hash/bytes/timestamp; exactly one candidate bears that name |
| 10 | 19:02:31 | Renderer authorizes (`openAuthorizedRenderFile` → `canAccessFile`) and converts exactly that ID | PDF rendered from the revision-bearing bytes; text matched, so visual checks passed; byte identity failed |

Nemotron manual flow (2026-12-21, user's real account; evidence
`/home/thaman/.cache/acas-nemotron-flow/`): the final tool call emitted only 3 files
(`work/nda-03-{review.json,redline.docx,accepted.docx}`) — under the limit — so **all three got
durable, non-expiring records** (`published-records.json`). The user's preview request did **not**
name a file ID ("Use that exact final accepted version—not an older same-name snapshot or the
redline. If you cannot identify it, say so."), and the model identified and rendered the durable
final accepted ID (`ef07ff22…0d9b`); rendered bytes identical to the final accepted copy
(`cmp` exit 0). The exact channel by which the model learned the ID (render-context listing vs. the
compacted summary present in the thread export) is not fully determined from the export, but both
channels require the durable record to exist — which is precisely what was missing in step 6 above.

## Answers to the assignment's questions

**Q1 — Which ID was selected; which bytes were the real deliverable?**
Selected: durable record `a86dd00d…6565` (`nda-03-accepted.docx`, 11296 bytes, sha `bf0b6241…9b01`,
1 pending `w:del`, context `execute_code_snapshot`, attached to the review-turn message with
`toolCallId` of the **failed** `accept_changes.py` call). Real final deliverable: 11109 bytes, sha
`e0fe84a0…3f10`, 0 revisions — it **never had a durable file ID**; it existed only as an expiring
proxy attachment (`file_id: null`) on the review-turn final message. Verified: `cmp` exit 1 on the
exported pair; independent `w:del`/`w:ins` counts (1 vs 0); `all-files-after-runs.json` (24 records)
contains no record with sha `e0fe84a0…`.

**Q2 — What could the model see at the selection boundary?**
Observed: the preview-turn `conversation.files` (four durable IDs), the model's think trace quoting
`a86dd00d…6565` as "the file_id for nda-03-accepted.docx", and the single render call with that
argument. Reconstructed from current source (not directly observed): the render context string is
built by `buildDocumentRenderContext` from `renderableFiles` = primed attachments + request/agent
attachments + tool-resources files (`packages/api/src/agents/initialize.ts` ~2979;
`api/app/clients/tools/util/handleTools.js` ~186); primed attachments come from
`getCodeGeneratedFiles` anchored on thread message `file_id`s (`initialize.ts` ~1822). Proxy-link
attachments (`file_id: null`) can never enter any of these. **The exact provider payload (system /
tool-context prompt) is not in the evidence cache — say so if asked; the context content above is a
source-based reconstruction corroborated by the model's own think trace.**

**Q3 — Why were some final links still expiring?**
Deterministic fallback degradation (count overflow in the final tool call's batch), **not**
incomplete/failed publication (no error events in the stream; the fallback path is by design and
completes), **not** stale observation (the DB projection confirms no durable record ever existed for
the final bytes), **not** snapshot recovery. The links were still inside their 24 h validity at
capture (created 2026-12-20T19:02:02Z, `expiresAt` 2026-12-21T19:02:02Z — exactly
`now + 86400000` as in `createDownloadFallback`, `api/server/services/Files/Code/process.js:348`;
captured 2026-12-21T00:34Z), so downloads succeeded; "expiring" describes the link type.

**Q4 — Deterministic contract failure or LLM choice?**
Both, chained. The publication degradation and the context invisibility are deterministic and
reproducible from source. Given that state, the model's choice was reasonable: exactly one candidate
carried the requested name, and the context offers no version/recency/hash disambiguation. The
renderer converting its requested ID correctly is not a converter bug (`render.ts`:
`openAuthorizedRenderFile` re-authorizes via `canAccessFile`; `convertOfficeDocument` converts those
exact bytes).

**Q5 — Where is the smallest enforceable improvement?**
At the publication decision in `preflightCodeOutputBatch` (see recommendation), reusing the existing
publication/registry/storage services. No new connector or artifact store.

## Root cause (evidenced)

`packages/api/src/files/code/preflight.ts`, `preflightCodeOutputBatch`: when a tool call's artifact
file list exceeds `limits.fileLimit` (agents default 10, `packages/data-provider/src/file-config.ts`
`assistantsFileConfig`, applied to `EModelEndpoint.agents`) and content inspection is inactive, the
function breaks at the limit, sets `configuredCountExceeded`, and returns
`entries.map((entry) => ({ ...entry, downloadFallback: true }))` — **all** retained entries, not
just overflow. `processCodeOutput` (`packages/api/src/files/code/process.ts:163`) then returns
`createDownloadFallback(...)` — an expiring proxy link with no durable record. Downstream,
`file_id: null` attachments are invisible to cross-turn hydration and to
`buildDocumentRenderContext`, so the turn's deliverables become unselectable by ID in later turns,
while earlier same-name durable snapshots remain selectable. This behavior is intentional and
test-covered (`preflight.spec.ts`: "preserves configured files above the inspection count as URL
fallbacks"), but no test covers its downstream consequence for deliverable visibility — that gap is
what the nda-03 counterexample exposed.

Contributing (not sufficient alone): `buildDocumentRenderContext` emits name-only lines
(`- <file_id> (<basename>)`), so even among durable same-name versions the model cannot distinguish
final from snapshot.

## Recommended minimal change (proposal — no patch applied)

> **Coordinator review:** do not implement Option A verbatim. The approved contract below and linked implementation plan preserve the existing attachment cap and hard-count fallback. Implementation has not started; no deployment is authorized.

**Option A (original investigation recommendation):** in `preflightCodeOutputBatch`, when the configured count is exceeded
**and inspection is inactive**, keep the in-limit entries on the durable path (no
`downloadFallback`) and degrade only the overflow entries to fallback links (so they still receive
expiring attachments instead of disappearing). When inspection is active, keep the current
fail-closed `UninspectableFileError` throw unchanged.

Files it would touch:
- `packages/api/src/files/code/preflight.ts` — the `configuredCountExceeded` degradation branch.
- `packages/api/src/files/code/preflight.spec.ts` — update the two count-overflow tests; add the
  regression test below.
- No change needed in `api/server/services/Files/Code/preflight.js` (pass-through wiring) or
  `process.ts` (already handles both entry kinds).

Compatibility risks:
- This changes deliberately tested behavior; the coordinator must confirm all-or-nothing degradation
  is not load-bearing for a content-policy guarantee. Note: with inspection **active** the code
  already throws (fail-closed), so durably publishing in-limit entries under inspection-inactive
  bypasses no inspection that would otherwise have run.
- Resource bounds are preserved: in-limit entries still pass through `prepare()` under the same byte
  budgets; count stays bounded by `fileLimit`; fallback entries download no bytes server-side.
- Behavior change: up to `fileLimit` files per tool call now persist durably where previously none
  did. That matches the intended meaning of `fileLimit`, but any deployment relying on overflow
  batches leaving no durable traces would notice.
- Ordering dependence: which files stay durable depends on the CodeAPI-reported artifact order. In
  the observed failure the deliverables were entries 1–2, but that ordering is not guaranteed; if
  order-independence is required, that is a follow-up design decision, not part of the minimal patch.

Alternatives (if A is rejected):
- **Option B:** enrich `buildDocumentRenderContext` lines with version metadata (e.g. `updatedAt`,
  byte size, sha prefix) so same-name durable versions are distinguishable (`render.ts` +
  `render.spec.ts`). Does **not** fix the observed failure — the final file had no durable ID at
  all — only reduces ambiguity among durable versions. Could complement A.
- **Option C (reject):** surface fallback attachments in the render context. `render_document`
  requires a `file_id` and re-authorizes via `getFile`; fallback links have none. Supporting them
  would need a new URL-based render input — new attack surface, not minimal.
- Per the brief: do **not** force every render to the newest same-name file; users may legitimately
  request older versions. Preserve exact-ID rendering and authorization.

## Regression-test sketch (deterministic, targets the real boundary)

1. **`packages/api/src/files/code/preflight.spec.ts` (RED today):** artifact with 12 files,
   `limits.fileLimit = 10`, no filters (inspection inactive). Assert the first 10 entries do **not**
   carry `downloadFallback` (durable path preserved) and overflow entries are handled per the chosen
   design. Today all 10 carry `downloadFallback: true` → fails. This is the exact condition that
   made nda-03's final accepted invisible.
2. **Boundary-visibility test (new, e.g. extend `packages/api/src/files/code/process.spec.ts`):**
   feed the preflight result for an overflow batch through `processCodeOutput` with mocked deps;
   assert the in-limit deliverable entry yields a stored file **with a `file_id`** that appears in
   `buildDocumentRenderContext` output, while an overflow entry yields a fallback with no `file_id`
   and is absent from the context. Today the deliverable yields a fallback → absent from the
   context → fails. This ties the publication decision to the selection boundary deterministically —
   not a filename or source-text assertion, and not merely "two different files".
3. Optional guard if Option B is ever added (`render.spec.ts`): two same-name durable files list as
   two distinct, distinguishable context lines.

A test-only failing reproduction was **not** executed: Node 24.22.3/npm 11.13.0 is unavailable on
this machine (only Node v22.22.1; `/tmp/acas-node24` disappeared at reboot), and the brief forbids
changing system packages or silently using Node 22 for app TS work. The sketches above are written
against the real functions and existing spec style so the implementing workhorse can run them
RED→GREEN under Node 24.

## Commands run

- `cmp -s` + `sha256sum` on `evals/nda/artifacts/nda-03/nda-03-{accepted,native-input}.docx`
  (exit 1; hashes match `RESULTS.md`) and `evals/nda/artifacts/nemotron-result/` pair (exit 0).
  Both directories verified to exist before claiming reproduction.
- Python (stdlib only) over the private caches: per-tool-call attachment counts and route
  classification from `nda-03-events.json`; file-record/sha mapping from `nda-03-files.json`,
  `nda-03-pdf-files.json`, `all-files-after-runs.json`; review-turn attachment inspection from
  `nda-03-pdf-messages.json`; `expiresAt` delta check (= exactly 86400000 ms); `w:del`/`w:ins`
  counts inside the exported DOCX pairs; Nemotron `published-records.json` /
  `pre-render-proof.json` / `thread-with-pdf.json` inspection (user request text, render tool-call
  args, summary content).
- `python3 -m unittest discover -s evals/nda -v` — 6 tests pass (scorer only; **not** a publication
  regression test, per the brief).
- Read-only source tracing: `packages/api/src/tools/render.ts`,
  `packages/api/src/files/code/{preflight,publication,process}.ts`,
  `api/server/services/Files/Code/{preflight,process}.js`,
  `api/server/controllers/agents/callbacks.js` (`enqueueCodeOutputBatch`, `createToolEndCallback`),
  `packages/api/src/agents/initialize.ts` (renderableFiles / getCodeGeneratedFiles anchoring),
  `api/app/clients/tools/util/handleTools.js`, `packages/data-provider/src/file-config.ts`, and the
  adjacent specs (`render.spec.ts`, `preflight.spec.ts`, `publication.spec.ts`).

## Limitations and remaining uncertainty

- No Node 24 → no TS test execution, no typecheck; investigation was read-only tracing plus offline
  Python evidence checks, as the brief allows.
- The exact provider payload for the preview turn is unavailable; render-context content is
  reconstructed from current source plus observed model think traces and conversation state.
- Whether the deployment overrode `fileConfig.endpoints.agents.fileLimit` is unknown; the default
  10 matches the observed cap (exactly 10 attachments per oversized batch).
- That the durable "accepted" snapshot was a pre-acceptance copy is inferred from byte-identity with
  the redline plus the attachment's `toolCallId` (the failed `accept_changes.py` call), not from
  reading the imported skill's script copy.
- The CodeAPI's artifact file ordering (which put deliverables first in the final call) was observed
  but its mechanism was not established; it affects which files would stay durable under Option A.
- The Nemotron pass is one manual diagnostic with a more explicit user request; it does not isolate
  which factor (durable publication vs. prompt wording) produced the correct selection, and it is
  not a benchmark.
- Private evidence was read scoped; no scoped handles, credentials, or whole transcripts were copied
  into this report. The fixture account was already deleted before this investigation; nothing was
  cleaned or modified.

## Stop point

Per the brief: no production patch applied. Coordinator reviews this evidence, selects the
behavior/architecture (Option A vs. B vs. combination), and writes the implementation-ready plan
with exact contracts, the RED→GREEN regression test, and done criteria.

## Coordinator review — 2026-12-21

**Verdict:** the source supports the publication mechanism. Accept the diagnosis as the working basis, but narrow Option A before implementation. The exact historical provider prompt remains unavailable; that limitation is not resolved by this review.

Independently checked `preflight.ts` and its full owning spec, the Express adapter, foreground callback, direct-tool controller, background harvest and run-artifact snapshot adapter. Offline Word checks reconfirmed the Qwen final/native pair differs (0/1 revision nodes) and the Nemotron pair matches (0/0). No application tests or live calls were run for this review.

### Required corrections to the proposal

1. **Do not return fallback attachments for files beyond `fileLimit`.** The existing collector breaks at the first additional non-inherited file; it deliberately returns at most the configured number. Option A's extra overflow links would exceed that cap. Keep the collector, truncation, ordering and inherited-file handling unchanged.
2. **Keep the existing hard-count fallback unchanged.** Independently of the configured count, more than `CODE_OUTPUT_PREFLIGHT_MAX_COUNT` retained entries currently causes a default-off batch to return fallbacks without downloading. Preserve that guard and its existing test. Do not reinterpret it as permission to download every configured entry.

### Approved narrow contract

When inspection is inactive, configured-count truncation **alone** must not mark the retained batch as download fallbacks. If the retained batch fits the existing hard count, run those retained entries through the existing bounded preparation loop. All other behavior stays unchanged:

- Configured limit2, artifact3, inspection off, enough byte budget: retain exactly2 entries, prepare both, no count-induced fallbacks; omit the third as before.
- Configured limit10, artifact19, final accepted/review files first: retain exactly10; prepare normally under the existing byte limits. This repairs the evidenced final-output loss.
- Configured limit12, artifact12, inspection off: preserve the existing all-fallback/no-download outcome. This is a separate hard-count guard, not the configured-overflow case being fixed.
- Active-inspection overflow at either count boundary: preserve the existing fail-closed exception before persistence.
- Preserve per-file/aggregate byte limits, transport-failure budget accounting, metadata/content checks, prepared-buffer reuse and exact-ID rendering. No new settings or dependencies.

Only the configured-overflow default-off expectation in `preflight.spec.ts` needs changing; the hard-count fallback test must remain green unchanged. Add a real publication regression using the existing Mongo/filesystem harness in `packages/api/src/files/code/process.spec.ts`: an older same-name accepted snapshot plus an in-limit final accepted entry from an oversized batch must yield distinct durable IDs, preserve each version's exact bytes, and expose the final ID through the render context. Do not fake success by assigning an ID to a fallback or using only a mocked processor.

**Remaining limit:** which entries are admitted is still order-dependent. This fix does not prioritize arbitrary final deliverables outside the configured cap, guarantee every generated file is durable, fix general revision acceptance, or auto-select the newest same-name version. Do not claim those outcomes.

**Approval / next:** the user approved this narrowed contract on2026-12-21. The [workhorse implementation plan](../plans/2026-12-21-output-handoff.md) is ready; execute only when assigned and return for review before deployment. No production code, runtime configuration, credentials or deployment were changed by this investigation/planning work. Node24 application-test execution remains outstanding.
