# Native Cited Chat Verification Plan — Assignment H

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans inline. Own routine test setup and execution; no second feasibility assessment or routine approval round. Steps use checkbox syntax for tracking.

**Goal:** demonstrate one normal model-generated, source-cited answer through LibreChat, closing the remaining basic functional proof for feature3.2.

**Architecture:** use the existing private `ACAS Vault Search (Pilot)` agent through genuinely authenticated native chat, with a fresh synthetic-only Project/conversation and two tiny documents. Keep local embeddings and the exact free chat model. Backend helper output or a fabricated assistant message is not end-to-end proof.

**Tech Stack:** deployed LibreChat/native Projects + `file_search`, current pinned RAG/pgvector/Ollama, existing OpenRouter free chat route. No new implementation or dependencies expected.

**Spec/authorization:** user selected the smallest remaining functional gap: normal cited chat. This completes the unverified chat portion of [E Task3](2026-12-21-free-vault-pilot.md#task3--normal-native-pilot-cleanup-and-report); [G](../reviews/2026-12-21-empty-ingestion-rollout.md) is deployed/accepted. Normal authenticated use of the existing owner pilot agent and saved owner-scoped provider configuration is authorized **only for fresh synthetic test resources**. Authorization does not supply a login or permit manufacturing one. Pipeline optimization remains the user's work.

## Global constraints

- **Zero API/provider billing.** Only current `OpenRouter / nvidia/nemotron-3.5-super-vl:free`, after confirming exact ID/zero advertised pricing and no paid model fallback; embeddings remain local `qwen3-embedding:0.6b`,1024 dims. No provider/model changes, account pools, spending/privacy/account changes or rate-limit evasion. One short chat turn; at most one bounded retry for a clear transient error on the same free route, not retries to improve an answer.
- **Real auth only.** Use an actual normal authenticated browser/session or ordinary supported login with legitimately available credentials. No session-DB reads, manually minted login/session JWTs or impersonation, browser-cookie/profile export, password/key reset, raw session capture or copying personal keys between accounts/global settings. Existing native internal service authentication runs unchanged. Let the native provider adapter obtain the owner's saved key normally; don't extract it or call the provider directly as a substitute for native chat. If no legitimate login/browser capability exists, report BLOCKED with the single concrete user action needed. Do not repeat backend-only tests and call that success.
- **Protect the actual account. NEVER call account self-deletion or reuse G's disposable-user cleanup under owner authentication.** Protected owner `6b26580b0dfc5d7d6fc0bb33`, original conversation `f59e5520-f112-5a16-9ffd-887d0034aa78`, original files and both saved agents remain untouched. Only new uniquely identified H conversation/Project/files may be created/deleted. No new skills or unrelated user resources in context.
- Use existing pilot agent `agent_ePWqsKFitNScQl-KWpM85` (`file_search` only), saved model/context/tools unchanged. No original conversation, private document text or sensitive memory/personalization may enter this synthetic cloud test. Do not alter global settings/agent instructions to force a pass.
- No pipeline tuning: chunking, models/vector space, relevance thresholds, reranking, prompts in saved agents, performance settings and data lifecycle guards stay unchanged. No image builds/restarts/deployments, source patches, dependency/lock changes, commits/pushes, worktree/stash changes or volume/cache deletion. If a genuine source/config bug blocks the flow, capture the precise failing boundary and minimal proposed correction for review; don't broaden or deploy a fix here.
- Evidence/scripts go under `/home/thaman/.cache/acas-native-cited-chat/` (dirs0700/files0600), not `/tmp`/build contexts. Retain only synthetic material and redacted diagnostics, no keys/session cookies/auth headers/scoped URLs or raw private UI/transcripts. Crop screenshots to fresh synthetic content if used.

## Review focus

1. False end-to-end proof: require the actual model's native chat/tool execution and persisted answer, not operator helpers or forged records.
2. Unsupported facts: answer values must come from uniquely identified uploaded sources, not the question itself.
3. Wrong citations: PDF source/page identity and DOCX passage identity must be real and openable.
4. Unauthorized/private cloud context: use normal auth and fresh synthetic-only context; no old owner resources.
5. Destructive cleanup: delete only exact newly created H resources, never the owner account or its existing data.

## Task1 — one normal cited answer, supported cleanup, report

**Files:** create `docs/superpowers/reviews/2026-12-21-native-cited-chat.md`; update `NEXT.md` and `HANDOFF.md`. Private fixtures/checks under the evidence directory; reuse self-contained generators in `integrations/rag-api/tests/fixture_docs.py` where useful. No application source/config changes.

**Inputs:** legitimate native authentication, unchanged live pilot agent/backend. **Output:** honest PASS/FAIL/BLOCKED with redacted functional proof and cleanup/preservation results.

- [ ] Establish real session access and exact free routing before inference. Record only scoped protected-resource metadata and the exact newly created H resource IDs privately. No need to replay G, old suites or full-corpus hashing. If auth is unavailable, stop with the concrete login action rather than inventing access.
- [ ] Normally upload/attach a fresh PDF with a blank first page and second-page clause requiring invoice payment within **37 days**, plus DOCX requiring **11 days' notice** for material-breach termination. Use unique synthetic names/marker; no other documents. Confirm the native Project has those exact files. Preserve raw fixture bytes/hashes privately; no direct vector/database insertion.
- [ ] In a fresh normal conversation using that Project and existing pilot agent, ask: **“Using only this Project's documents, what is the invoice-payment deadline and the notice period for termination for material breach? Use file_search and cite each answer.”** Don't supply the expected numbers in the question. Observe the real native stream/tool activity and generated final answer; persist/reload it through normal chat, not injected database rows or hand-written model output.
- [ ] Assert: actual `file_search` executed against the H resources; final answer gives37 and11 days supported by the respective sources; persisted native citation metadata resolves to the exact uploaded file IDs; PDF page is2; DOCX has correct file/passage without an invented page. Open citations through the normal UI/source flow while files exist. A model merely printing citation-looking text or returning a list of backend sources is not PASS. If UI/browser verification isn't possible, state that limit instead of silently equating API metadata with click-through proof.
- [ ] Delete only the new H conversation/Project/files through supported authenticated fenced paths after evidence capture; verify their scoped records/vectors/primary bytes are gone and original account/agents/conversation/files remain. Never delete the actual owner; don't use fixture-user account-deletion helpers. If cleanup refuses, stop that destructive action and report exact residuals—no raw DB/object erasure or guard bypass.
- [ ] Report≤60 lines plus reproducible commands/actions: PASS/FAIL/BLOCKED; actual auth surface/model/free basis; normal chat/tool/persistence evidence; factual/citation/click-through assertions separately; cleanup/preservation; limits and private evidence paths. No secret values, provider bodies or raw sessions. If blocked by login/quota/bug, identify the precise boundary and one next action, not another architecture survey. Update status docs honestly; backend-only E evidence cannot close this gap.

**Self-review:** scope is one functional smoke, not retrieval/legal quality evaluation, optimization or full Vault parity. All five review risks have explicit gates/assertions. No new source/deployment permission is implied. Delegate execution through the existing human-relay arrangement; no background worker has been launched.
