# Native Inline Citations — Diagnosis & Bounded Fix Proposal (2026-12-22)

Status: **Part A + Part B implemented, offline- AND live-verified (2026-12-22) — native inline
citation markers now emitted and binding correctly.** Deployed image:
`acas-librechat:cite-compliance-fix-20261222T085112Z` (sha 807642ab302a) on the API container
only; rollback chain preserved in `integrations/compose.render-tool.yaml`
(`acas-librechat:cite-binding-fix-20261222T070243Z` sha 96182205f26d, then `acas-librechat:local`
sha256:f3572f12…). Evidence: `/home/thaman/.cache/acas-native-cited-chat/` (0700/0600).

## Finding 1 (observed in H): model emitted plain labels, not native markers

- The captured final answer cites with `[Source: <file>, Anchor: turn0file0]` — plain text,
  **no `\ue202` prefix** (one backslash + `ue202`, confirmed by raw-byte inspection of the
  capture, the instruction template, and the renderer regex).
- The renderer (`client/src/utils/citations.ts:38`, `STANDALONE_PATTERN`) **requires** the
  `\ue202`/U+E202 prefix before `turn{N}file{M}`. Offline repro (`reproduce-citations.js`):
  captured answer → **0 markers**; literal-form and Unicode-form controls → both match.
  The renderer works; the answer simply contains no markers.
- The model **did** receive the protocol: `fileCitations` was true (proven by `Anchor:
  \ue202turn0fileK` lines in the tool outputs — `packages/api/src/files/rag/search.ts:158`
  only emits those when citation sources are selected — and by persisted citation
  attachments, which `processFileCitations` only builds with FILE_CITATIONS access).
  Instructions live in the tool description (`api/app/clients/tools/util/fileSearch.js:128-134`).
- Root cause layer: **model compliance** on the exact free model — it paraphrased the anchor
  into a bracketed label, dropping the mandatory prefix. Instruction formatting is a
  contributing factor (marker shown only inside a quoted example sentence).

## Finding 2 (latent, proven): cross-call anchor misbinding — wrong source even with compliance

Two contract mismatches between anchor emission and frontend binding:

1. **Server hardcodes the turn**: `search.ts:158` emits `Anchor: \ue202turn0file${citationIndex}`
   for **every** tool call — `turn0` always, index restarted per call.
2. **Frontend assigns turns by persisted attachment order**:
   `packages/chat/src/components/messages/useSearchResultsByTurn.ts` increments
   `agentFileSearchTurn` per file_search attachment in array order; binding is
   `searchResults[turn]['references'][index]` (`client/src/components/Web/Context.tsx:48-52`).

The H capture proves persisted attachment order can differ from tool-call content order:
content parts are [call 1 (invoice), call 2 (termination)], but persisted attachment 0 is
**call 2** and attachment 1 is call 1 (parallel calls persist in completion order).

Offline simulation with the capture's exact shapes (`reproduce-citations.js` D1–D3): had the
model copied anchors **verbatim**, the invoice citation (`turn0file0`, emitted by call 1 **for
the PDF**) would bind to attachment 0's `references[0]` = the **DOCX** — a wrong-source inline
citation. D2/D3 bind correctly only by coincidence of the reversed order. So Fixing Finding 1
alone (model compliance) would still ship wrong answer-to-source binding for multi-call answers.
Single-call answers bind correctly today (one call → one attachment → turn 0).

## Smallest correction proposal (for agreement — nothing implemented)

**Part A — binding contract (deterministic, code-level).** Make both sides compute `turn` as
the file_search call's ordinal **in message content order**:
- Server: pass a per-request call ordinal into `executeFileSearchQuery` (the tool callback can
  read `config.toolCall.id` — verified in `@langchain/core/dist/tools/index.js:128`; a
  closure-scoped counter in `createFileSearchTool` counts invocations within the request) and
  emit `turn${ordinal}file${citationIndex}` instead of hardcoded `turn0` (search.ts:158).
- Frontend: assign attachment turns by matching each attachment to its tool_call content part
  via `toolCallId` in content order (attachments carry `toolCallId`; content parts carry the
  same ids), instead of raw attachment array order (useSearchResultsByTurn.ts).
- Blast radius: 2 small diffs (one server template + parameter plumbing, one frontend ordering);
  no protocol/format change, no retrieval change, marker format unchanged.

**Part B — instruction formatting (probabilistic, model-level).** Tighten
`fileSearch.js:128-134` so the marker is presented as a standalone copy-verbatim token and the
leading `\ue202` is explicitly required (bracketed `[Source: …]` labels explicitly called out as
non-citations). Cheap, but model-dependent — cannot be proven without a bounded live re-run.

Recommendation: agree **Part A first** (it is the proven defect; regression below is fully
offline). Part B is optional and only verifiable with a separately authorized bounded live turn.

## Meaningful regression design (offline, RED-first)

1. **Server seam** — new `packages/api/src/files/rag/search.spec.ts`: two sequential
   `executeFileSearchQuery` calls (mocked `httpClient`) with distinct results; assert call 2's
   anchors carry `turn1` (RED today: hardcoded `turn0`), anchor index matches
   `selectFileCitationSources` order, and the single-call case still emits `turn0`
   (preservation).
2. **Frontend seam** — `useSearchResultsByTurn` test with the H-capture shape: two file_search
   tool_call content parts (A then B) with attachments persisted **reversed** (B first, matched
   via `toolCallId`); assert turn 0 = A's attachment, turn 1 = B's (RED today: array order).
3. **End-to-end binding** — offline test combining both seams with the capture's exact data:
   markers copied verbatim from each call's tool output into an answer text, parsed with the
   real `STANDALONE_PATTERN`/plugin, resolved through the real `useCitation` mapping; assert
   each citation resolves to the fileId its anchor was emitted for (RED today: D1 misbinds
   invoice→DOCX). This is the actual answer-to-source binding regression.
4. Live verification (one synthetic turn, exact free route) only after separate authorization.

## Not in scope

No retrieval/chunking/threshold/model changes; no citation-system replacement; no marker format
change; existing residuals (`/local/embed`, `/embed-upload` false-success) untouched.

## Implementation status (Part A — added 2026-12-22)

Changed paths:
- `packages/api/src/files/rag/search.ts` — `turnIndex?: number` option (default 0); anchors emit
  `turn${turnIndex}file${index}` instead of hardcoded `turn0`; exported `SearchOptions`,
  `SearchFile`, `FileSearchResult`.
- `packages/api/src/files/rag/handler.ts` (new) — `createFileSearchTurnTracker` (ordinals keyed by
  toolCallId so retries/resumes keep their ordinal), `parseFileSearchInvocation` (plain input,
  raw ToolCall shape, config.toolCall.id), `createFileSearchHandler` (per-request handler).
- `packages/api/src/files/index.ts` — barrel export for the handler module.
- `api/app/clients/tools/util/fileSearch.js` — wiring only: builds the tool from
  `createFileSearchHandler` (logic moved to packages/api per AGENTS.md module boundaries).
- `packages/chat/src/components/messages/useSearchResultsByTurn.ts` — pure
  `assignFileSearchTurns(attachments, contentParts)`: turns follow tool-call content order
  matched via toolCallId; array-order fallback after content ordinals for legacy/share views.
- `packages/chat/src/components/messages/useAttachments.ts`, `MessageParts.tsx`,
  `ContentRender.tsx`, `client/src/components/Share/Message.tsx` — pass message content through.
- `packages/chat/src/components.ts` — export `assignFileSearchTurns`.
- `api/test/app/clients/tools/util/fileSearch.test.js` — mock updated for the new export.

Tests (RED → GREEN, pinned Node 24.22.3):
- `packages/api/src/files/rag/search.spec.ts` (new): turn-ordinal contract was RED pre-fix
  (1 failed / 3 passed), now 4/4; preservation cases (default turn0, relevance filter, index
  order) green throughout.
- `packages/api/src/files/rag/handler.spec.ts` (new): 10/10 (tracker dedup, input shapes,
  per-invocation ordinals, retry reuse, empty-query validation).
- `packages/chat/src/components/messages/useSearchResultsByTurn.spec.ts` (new): content-order
  tests were RED pre-fix (2 failed / 3 passed), now 5/5 incl. legacy fallback preservation.
- `client/src/components/Web/__tests__/fileCitationBinding.test.ts` (new): end-to-end binding
  with the H-capture reversal — 3/3; pre-fix misbind (invoice marker → DOCX) proven separately
  through the real built code (`redproof-prefix-misbind.log` in the evidence dir).
- Existing suites re-run green: api fileSearch.test.js 23/23, handleTools 63/63; packages/api
  rag suites 26/26; packages/chat related specs 31/31 + 5/5; client Web/citations specs 44/44.
- Typecheck clean: packages/api, packages/chat, client (exit 0 each). Scoped import sorter run;
  packages/api + packages/chat dist rebuilt after final edits.

## Live verification (2026-12-22, one bounded synthetic turn, exact free route)

Deployed `acas-librechat:cite-binding-fix-20261222T070243Z` on the API container only (all four
overlays; `--no-deps`; non-target containers untouched; rollback tag preserved). One ordinary
owner login (credentials destroyed after; logout 200), fresh synthetic Project (marker
`L2A130C0B`), same 37-day PDF / 11-day DOCX shapes, one turn with the pilot agent asking the
plan's question. Results (`h2-live-result.json`):

- **Server fix live, proven**: 2 `file_search` calls; anchor tokens per call in content order
  were `[[0,0]]` then `[[1,0],[1,1]]` — call 2's anchors now carry `turn1` (pre-fix: hardcoded
  `turn0` for every call). `server_ordinal_fix_live: true`.
- **Facts/sources unchanged**: answer gave 37 and 11 days; both exact file ids in persisted
  citation sources; PDF `pages: [2]`, DOCX `pages: []`; unique marker in all source content;
  persistence reload OK.
- **Finding 1 persists**: `native_marker_count: 0` — the model again emitted plain
  `[file, Anchor: turn0file0]` labels (it reused `turn0file0` for the second fact even though
  call 2's anchors now read `turn1file*`). Inline citations still do not render; **Part B
  (instruction tightening) or another compliance mechanism remains the open gap** for actual
  UI inline citations. Note the model's non-compliance accidentally avoided a misbind this run.
- Frontend fix: shipped in the image (fresh vite build from current source, verified in-image);
  binding correctness proven by the committed offline e2e regression + the live turn map
  computed with the fixed content-order contract.
- Cleanup via supported paths only (conversation + 2 messages, guarded file deletes, project);
  baseline restored exactly (1 user / 34 files / 52 messages / 20 conversations / 0 projects,
  vector index 0 rows); credentials shredded; logout 200.

## Part B (marker compliance) — implemented and live-verified (2026-12-22)

Changes:
- `api/app/clients/tools/util/fileSearch.js` — citation instruction rewritten: marker presented
  as a standalone copy-verbatim token with its leading backslash spelled out, per-call turn
  numbering made concrete (`turn0file0…` / `turn1file0…`), bracketed `[Source: …]` labels
  explicitly forbidden, multi-file composite example retained. Runtime emission verified at one
  literal backslash (char-code check).
- `packages/api/src/files/rag/search.ts` — one-line citation reminder appended to the tool
  output when citations are enabled (placed where the model reads the anchors), carrying the
  call's own turn ordinal.
- Tests: `packages/api/src/files/rag/search.spec.ts` +2 (reminder present/absent; RED→GREEN),
  `api/test/app/clients/tools/util/fileSearch.test.js` +2 (description content incl. one-backslash
  marker via char-code check, per-call turn text, bracketed-label prohibition; RED→GREEN).
  Suites after change: api fileSearch 25/25, packages/api search.spec 6/6; typecheck clean.

Live re-test (image `acas-librechat:cite-compliance-fix-20261222T085112Z`, sha 807642ab302a;
also doubles as the Vault §3.2 multi-doc comparison slice): 3 synthetic docs (37-day PDF p2,
11-day DOCX, 2%/month late-fee TXT, marker `MCD8EC136`), comparison question → **3 file_search
calls with anchors turn0/turn1/turn2 per call**, and the answer emitted **6 native `\ue202`
markers** (was 0 pre-Part-B) in a cited comparison table: invoice→`turn0file0`→PDF,
termination→`turn1file0`→DOCX, late-fee→`turn0file1`→TXT — each resolving to the correct file
under the content-order contract. Facts 37/11/2% all correct; PDF `pages: [2]`, DOCX `[]`;
cleanup exact (baseline 1/34/52/20/0, vectors 0), credentials destroyed, logout 200.
(`h3-live-result.json`, `h3_live.py` in the evidence dir.)

Remaining limits: UI click-through still not browser-tested (no browser automation channel) —
marker parsing/binding is proven by the committed regressions + live capture resolution, not by
clicking. Model compliance is prompt-dependent; if it regresses on other models, the reminder
line and description are the levers.

## Vault §3.2 live demos (h4) + tracked-changes engine (2026-12-22, post-Part-B)

**h4 — §3.2 extraction + drafting, same conversation** (`h4-vault-result.json`, `h4_vault.py`):
- Turn A (extraction): 6 file_search calls over 3 synthetic vault docs; answer was a clause
  table with **3 native markers**, each resolving to the correct source under the content-order
  contract.
- Turn B (drafting follow-up, same conversation, `parentMessageId` chained): breach-notice
  letter quoting clauses, **3 markers, 0 new file_search calls**.
- Cleanup exact (DELETE conversation 201 / files 200 / project 200, logout 200); baseline
  re-verified after the run: users 1, files 34, messages 52, convos 20, projects 0, vault
  synthetic files 0, pgvector rows 0; credentials file shredded, auth dir removed.

**New finding — cross-turn citations don't resolve (not yet fixed).** Turn B's markers
reference Turn A's tool calls, but attachment/turn resolution is per-message
(`useAttachments` per message; `Citation.tsx` returns `null` when unresolvable), so Turn B's
markers render as nothing in the UI — drafted documents in follow-up turns silently lose their
citations. Candidate fixes, in order of invasiveness:
1. **Part C (instruction lever, cheap):** extend the Part B description/reminder so the model
   re-runs `file_search` in follow-up messages when it intends to cite — then the drafting
   message owns its attachments and ordinals. Proven lever (Part B took markers 0→6).
2. Deeper: conversation-level attachment resolution, which requires globally-unique turn
   ordinals — the server tracker is currently per-request, so ordinals restart each message
   and would collide in a conversation-wide map. Not proposed now.

**§2.5 tracked-changes engine built (not yet wired into a live agent):**
`integrations/skills/docx/scripts/revisions.py` — pure stdlib (zipfile + ElementTree),
`list` / `accept` / `reject` with `--ids`, handles `w:ins`/`w:del`/`moveFrom`/`moveTo`/
`rPrChange`/`pPrChange`/deleted-paragraph-marks (accept merges paragraph into next) and range
markers; unsupported revision types are left tracked and flagged. `test_revisions.py` 9/9
unittest pass; CLI smoke verified (accept ids 1,3 then reject rest → exact expected text).
`integrations/skills/docx/SKILL.md` documents it. Replaces the LibreOffice-dependent
`accept_changes.py` (fails in sandbox, accept-all only). In-sandbox `execute_code` verification
is blocked on the user restoring the code-interpreter stack (user stopped it ~12h prior, exit 0).
Per-change accept/reject UI remains phase 2.

## Part C (cross-turn re-search instruction) — implemented, deployed, FAILED live (2026-12-22)

Changes (both levers):
- `api/app/clients/tools/util/fileSearch.js` — new description bullet: citations only render in
  the message whose file_search calls produced the anchors; in a follow-up message, call
  file_search again in THIS message for each source cited and use the fresh anchors.
- `packages/api/src/files/rag/search.ts` — reminder extended: cite only anchors from this
  message's own tool results; to cite a source from an earlier message, call file_search again.
- Tests RED→GREEN: `api/test/.../fileSearch.test.js` +1 (26/26), `packages/api/src/files/rag/
  search.spec.ts` +1 (7/7), handler.spec 10/10; tsc clean; dist rebuilt.
- Deployed: `acas-librechat:cite-cross-turn-fix-20261222T091807Z` (sha d7766b7c96a6), API-only
  recreate, chat 200; rollback chain in `integrations/compose.render-tool.yaml` now
  cite-cross-turn-fix → cite-compliance-fix (807642ab302a) → cite-binding-fix (96182205f26d) →
  acas-librechat:local (f3572f12…).

Live result (h5, two runs, marker PA8636F70 retained per owner approval): **instruction lever
insufficient — n=2 failures.** Both runs: turn A (extraction) fine (3 markers within its own
7 calls); turn B (drafting follow-up, same conversation) made **0 file_search calls**, emitted 3
markers referencing turn A's ordinal (turn2), and its persisted message has `attachments: []` →
markers unresolvable → `Citation.tsx` returns null → invisible in UI. The model copies anchors
from conversation history instead of re-searching, despite the description bullet and reminder.

**Marker format variance (diagnostic finding):** the model emits either the private-use char
U+E202 (h3/h4 runs) or the one-backslash ASCII sequence `\ue202` (h5 runs) — frontend
`client/src/utils/citations.ts` STANDALONE_PATTERN handles BOTH formats, so rendering is fine;
only measurement scripts must match both. (h5's first regex was broken by write_file backslash
doubling; fixed by building the pattern from chr(92); verified against all 3 formats.)

**Retained demo (owner-approved):** conversation `5c2973a9-9e79-543d-8ff3-c7e2fa7e706f` (title
"New Chat", top of chat list), project `6b2a431d58651775e66ae68b`, 3 files marker PA8636F70,
3 vector rows. Turn A citations resolve/clickable; turn B demonstrates the cross-turn bug live.
Baseline with intentional delta: users 1, files 37, messages 56, convos 21, projects 1,
vectors 3. Delete on owner request.

**Next options for cross-turn citations (owner decision pending):**
(a) Frontend fallback resolution — resolve unresolvable markers against earlier messages
    (most-recent-first). Smaller, but heuristic: per-request ordinals restart each message, so
    multi-call conversations can misbind (wrong source) — unacceptable for legal citations.
(b) Server conversation-unique ordinals (derive ordinal offset from prior file_search calls in
    the conversation thread) + frontend conversation-wide ordinal→attachment map. Deterministic,
    no ambiguity; larger change (request-path history query + frontend resolution rework).
(c) Defer/document as known limitation.

## h6 — revisions.py verified IN the real code sandbox (2026-12-22, PASS)

Uploaded `revisions.py` + synthetic tracked-changes DOCX (built by test_revisions.build_docx)
as message files (tool_resource=execute_code; files land at /mnt/data/) to a fresh conversation
with the ACAS Documents agent. The agent made 4 bash_tool calls; captured outputs:
- `list`: all 7 revision ids with correct types (ins/del/rPrChange/paragraphMarkDel/moveFrom/
  moveTo + range markers), authors and texts correct.
- accept-all text byte-exact vs unit tests: 'Hello beautiful worldOld textBoldTailmoved here'
- reject-all text byte-exact vs unit tests: 'Hello worldOld stale textBoldghostTailmoved away '
All 6 script checks true. Cleanup exact (conversation 201, files 200, logout 200); creds
shredded. Evidence: `h6-revisions-result.json`, `h6-stream.jsonl`, `h6-revisions.log`.
§2.5 engine is now verified end-to-end at engine level. Remaining §2.5 work: re-import the
docx skill bundle (native /api/skills/import — mutates the owner's saved skill catalog, needs
owner go-ahead) so agents can invoke revisions.py as a skill script, and the per-change
accept/reject UI (phase 2).

## Ops lessons (this round)
- Plain `nohup ... &` background jobs are killed between bash tool calls → one orphaned h5 run
  (cleaned up via supported paths; its session token was never logged out, expires on its own).
  Use the Runtime `tools.process.start` background mechanism for long live scripts.
- `write_file` content and bash heredocs escape backslashes differently; build regexes
  programmatically (chr(92)) and verify bytes via repr(), never by eye.

## Option B root cause + fix, live-verified (2026-12-22, final)

**Root cause (found via h7 run 1, marker B396CFA87):** `loadTools` runs more than once
per request (graph construction + event-driven execution). Each run built a
`createFileSearchHandler` with its own turn tracker, so parallel file_search calls were
split across independent counters and received **duplicate ordinals** — persisted tool
outputs showed two distinct calls both anchored `turn2` (call-8008bb67 with 1 source and
call-8f700ce9 with 3 sources). Order-based ordinal assignment (invocation order vs
persisted content order vs attachment array order) cannot survive this; Part A's
assumption "invocation order equals content order" is disproven by the capture.

Additionally, `processFileCitations` (api/server/services/Files/Citations/index.js)
rebuilt the attachment payload as `{ sources }` only, stripping the artifact's
`turnIndex` stamp — so the frontend could not key by the server's ordinal.

**Fix (image `acas-librechat:cite-ordinal-uniqueness-20261222T101032Z`, sha e5da4149d04e):**
1. One tracker per request, cached as a **promise on `req`** (race-free against
   concurrent factory invocations) and shared across every handler instance;
   `createFileSearchHandler` accepts an external `tracker` dep.
2. `processFileCitations` persists `turnIndex` into the attachment payload when present.
3. Frontend (from the earlier Option B pass): conversation-wide resolution map keyed by
   stamped ordinals, provided by MessagesView, merged in useAttachments (local wins);
   content-order counting remains only as the legacy fallback.

**Live verification (h7 run 2, marker BD986214D, convo 0c1a3f2f-9a64-5019-b7fc-20d4ba188fc3):**
- 8 parallel calls → anchor ordinals 0–7, **each used exactly once, zero duplicates**
  (verified in persisted tool outputs).
- Persisted attachment stamps `[2,0,1,3,4,5,6,7]` — unique, complete (array order is
  completion order; stamps are the authority).
- Turn A (extraction): 3 markers, all resolve to the correct files.
- Turn B (drafting follow-up, same conversation, **0 new file_search calls**): 3 markers
  referencing turn A's calls — **all resolve** via the conversation-wide map. Cross-turn
  citations work without requiring the model to re-search (Part C's instruction lever
  remains unreliable and is no longer load-bearing).
- Demo left in place per owner approval (project 6b2a4d20333d020309ed2495, 3 files
  marker BD986214D). Baseline with intentional delta: users 1, files 37, messages 56,
  convos 21, +1 project, +vectors for the 3 demo files.
- Note: the v2 ack/stream API pattern used by the test scripts delivers everything via
  `message` events (no separate attachment events), so streamed-stamp capture reads 0;
  the UI resolves from persisted stamped attachments after completion.

**Ops lessons added:** DELETE endpoints can return HTTP 200 with an SSE-wrapped error
body — always inspect response bodies; the UA middleware (api/server/middleware/
uaParser.js) rejects non-browser User-Agents with "Illegal request", so scripts must
send the full browser UA string. Skill file downloads return a JSON envelope
({content, isBinary, bytes}) — extract `content` (base64 when isBinary) and verify
against `bytes`. Skill imports refuse duplicate names (409); update existing skills via
the per-file route (form-body `relativePath`; SKILL.md is reserved and goes through
PATCH /api/skills/:id with `expectedVersion` + full `body`).
