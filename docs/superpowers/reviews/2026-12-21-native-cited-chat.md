# Native Cited-Chat Verification — Assignment H (2026-12-21)

**Reviewed outcome: PARTIAL — native chat/retrieval/facts/source attachments passed; native inline citations not demonstrated.** The initial PASS claim was too broad. The actual model answer used plain `[Source: filename, Anchor: turn0file0]` labels, not the marker syntax consumed by the native citation renderer. See the review below; feature3.2's complete cited-answer flow remains open.

**Auth surface (real auth only).** Ordinary supported login `POST /api/auth/login` with
owner-supplied credentials; response user id verified = protected owner `6b26580b0dfc5d7d6fc0bb33`
(ADMIN). No session-DB reads, minted JWTs, cookie/profile export, raw session capture, or
fixture-account substitution. Browser auth was investigated first and correctly not used (owner's
Firefox profile holds a prior login, but no debug/automation port exists and reading its session
values is forbidden raw session capture — `auth-surface-investigation.md`). Credential/token lived
only in a private 0700 dir outside evidence, used once, shredded after; session ended via normal
`POST /api/auth/logout` (200).

**Model / free basis (verified before inference).** Pilot agent `agent_ePWqsKFitNScQl-KWpM85` via
normal `GET /api/agents/:id`: model `nvidia/nemotron-3.5-super-vl:free`, tools `['file_search']`
only, saved config unchanged. OpenRouter custom endpoint, `user_provided` key; owner's saved key
present (count 1, never extracted — the native provider adapter obtained it normally); zero
advertised pricing for the `:free` variant confirmed against public catalog listings. Persisted
response metadata records `model: nvidia/nemotron-3.5-super-vl:free`, `provider: openrouter`,
usage input 1890 / output 413 tokens. Embeddings stayed local `qwen3-embedding:0.6b`. One turn,
no retry, zero billing.

**Normal chat / tool / persistence evidence.** Fresh synthetic Project (unique marker
`HD26C5453`): PDF with blank page 1 + 37-day clause on page 2, DOCX with an 11-day
material-breach notice clause; normal `POST /api/files` upload (both `embedded: true`), attached
via `POST /api/projects/:id/files`; project listing matched exactly the two new file ids; raw
fixture bytes + sha256 preserved. One turn through the browser's exact route
`POST /api/agents/chat` (protocol-v2 ack → `GET /api/agents/chat/stream/:streamId`, 131 SSE
events) asking the plan's exact question (numbers not supplied). Real tool activity: 2 persisted
`file_search` calls; attachment sources carry the exact H file ids with marker `HD26C5453` in
retrieved content. Persistence: final event persisted the conversation (user = owner,
`chatProjectId` = H project, agent = pilot); normal reload `GET /api/messages/:conversationId`
returned the verbatim question and the generated answer.

**Original recorded assertions (source attachments, not proof of inline citation rendering).** Factual: answer states **37 days** (invoice PDF §4.7) and **11
days** (termination DOCX §7.3) — PASS. `file_search` against H resources: 2 calls, sources =
exact H file ids, marker in content — PASS. Persisted citation metadata resolves to the exact
uploaded file ids (PDF `4320f9be…`, DOCX `039645f9…`) — PASS. Page identity: PDF `pages: [2]`
(blank first page), DOCX `pages: []` (no invented page) — PASS. Source openability: both cited
files open via normal authenticated `GET /api/files/download/:userId/:fileId`, HTTP 200, sha256
byte-identical to fixtures — PASS. UI click-through: **not performed** — no browser automation
channel exists on this machine; per plan this limit is stated, not equated with click-through
proof (verification used persisted native citation metadata + the normal download endpoint).

**Cleanup / preservation.** Supported authenticated paths only: `DELETE /api/convos` (1
conversation + 2 messages), guarded `DELETE /api/files` (2/2, 0 failed), `DELETE /api/projects/:id`
(1). Account self-deletion never called; owner account never touched. Verified gone: H file
records 0, H conversation/messages 0, H project 0, pgvector rows for H file ids 0 (index total
back to 0), primary bytes removed from `/uploads`. Baseline restored exactly: users 1, files 34,
messages 52, conversations 20, projects 0. Owner, both saved agents, both protected conversations
(`f59e5520…`, `17d4fe93…`) and the saved OpenRouter key all present.

**Limits.** Single turn on the single exact free route; free-tier rate limiting possible (not hit).
UI click-through not performed (above). LibreChat access JWTs are stateless: the destroyed token
remains valid until natural expiry (refresh cookie cleared by logout); the owner shared the
password in chat — rotation recommended.

**Evidence (private, 0700/0600; grep-verified no keys/tokens/credentials).**
`/home/thaman/.cache/acas-native-cited-chat/`: `h-state.json` (H ids + fixture sha256),
`h-stream.jsonl` (131 SSE events, synthetic only), `h-verify.json`, `h-cleanup.json`, `fixtures/`
(raw bytes), scripts `h_flow.py` / `h_chat.py` / `h_verify.py` / `h_cleanup.py`,
`auth-surface-investigation.md`.

**Reproduce.**
```bash
cd /home/thaman/.cache/acas-native-cited-chat
python3 h_flow.py     # fixtures + normal upload + project + attach
python3 h_chat.py     # one native turn + SSE capture
python3 h_verify.py   # normal reload + assertions + source open
python3 h_cleanup.py  # scoped delete + preservation checks
```
Login first via `POST /api/auth/login` with legitimately available owner credentials; the token
reaches the scripts through a private 0700 dir and is never written to the evidence dir.
These are archived one-off helpers, not an instruction to replay H or a self-validating test suite.

## Review — PARTIAL, one functional gap remains

**What this verified:** real authenticated native chat generated both source-supported facts, with two `file_search` calls and the correct source IDs/PDF page2. Saved reload/download checks passed; cleanup evidence was reviewed and canonical `/app/uploads` fixture paths independently confirmed absent. No fresh login, inference or deployment was performed during review.

### Must fix before claiming native cited-answer completion

1. **Plain source labels are not native inline citations** (`client/src/utils/citations.ts`, `client/src/components/Web/plugin.ts`, captured final answer in `h-stream.jsonl`). The actual answer has two `[Source: ..., Anchor: turn0file0]` labels and **zero matches** for the renderer's real `STANDALONE_PATTERN`. The same imported pattern recognizes both literal-escape and Unicode native-format controls. Source attachments and successful file downloads do not prove that those answer labels render as linked citations. Both labels repeat the same bare anchor; whether cross-call indexing is a separate defect is not established. The native citation instruction/formatting/binding path needs diagnosis and a minimal functional correction or stronger evidence—not retrieval tuning or a replacement citation system.

The verification helper checked facts/tool calls/source attachments but not native citation syntax; it also prints `VERIFY_PARTIAL` without a failing exit code. Its exit status is not sufficient proof. Future verification must assert actual answer-to-source binding and fail on missing/invalid native citations.

**Verdict:** accept the authenticated Q&A/retrieval/source-metadata proof, **not** the full native-inline-citation PASS. UI click-through, load and broader legal/retrieval quality remain unchecked. Private independent checks: `/home/thaman/.cache/acas-native-cited-chat/review/result.json`. No source/config changes or additional live tests are authorized by this review.
