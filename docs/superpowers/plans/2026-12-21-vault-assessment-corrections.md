# Assignment D1 — bounded Vault assessment corrections

**Authorization:** continuation of the approved read-only Assignment D, not approval for implementation, embeddings charges or configuration changes. Native Projects + file_search + existing RAG remains the preferred reuse direction. Do not repeat the whole assessment or reopen Office work.

**Input:** `docs/superpowers/reviews/2026-12-21-vault-reuse-assessment.md`, including its coordinator review. **Output:** `docs/superpowers/reviews/2026-12-21-vault-reuse-assessment-r1.md` (target≤90 lines plus necessary source references). Explicitly supersede unsupported G3/G4 and readiness claims; preserve the original report as history.

## 1. Correct G3 before proposing any vector deletion

- The proposed helper is not a pre-reembed deduper: `packages/api/src/files/rag.ts:136` skips `embedded:false`, whereas `agents/initialize.ts:352` queues files only when they are not already embedded. The deletion helper also requires complete ownership and a safe writer-rollout cutoff (`rag.ts:145-163`). Do not set/bypass these guards to make a proposed fix work.
- Deleting existing vectors before a replacement succeeds can lose a good index on provider failure; a concurrent older retry could erase newer work. Global file/namespace deletion is not an atomic replacement protocol.
- Trace existing `files/provision/callback.ts`, `files/operations.ts`, vector bridge and pinned RAG ingestion cleanup/query paths. Distinguish: repeated rows retained; duplicate passages actually returned; serialized/idempotent application provisioning; failed-attempt compensation. Show the precise remaining counterexample if any.
- Correct the claim that `PROJECT_RESOURCES_CHANGED` or attempt ordering proves ingestion/delete fencing. The409 is a turn-admission consistency check; the RAG attempt helper attaches identity/orders rows. Find the actual write/delete fence or label it unproven. Recommend no source patch unless a real gap is established; do not design a new job engine.

## 2. Correct G4: policy filtering is not prompt-injection detection

- `protection/runtime.ts:160-190` compiles configured PII/pattern policies, not a general detector of malicious document instructions. A configured regex blocking a sample phrase would not establish injection safety.
- Trace the **actual Agents provider-call path**, including returned tool text/artifacts, to determine which existing model-bound checks run. `middleware/modelBoundContent.ts:3168` and `api/app/clients/BaseClient.js:324` are starting points, not proof that the Agents loop uses them. Do not infer a missing global policy check solely because `rag/search.ts` returns text without calling a filter locally.
- Separate policy enforcement, untrusted-evidence treatment and tool authorization. If a real configured-policy bypass exists, identify its exact contract and smallest shared enforcement boundary; otherwise retract the proposed extra filter. Do not propose that DLP “solves prompt injection.”
- Planning preference: first validation should use a dedicated **file-search-only** agent, leaving ACAS Documents and its code/render tools unchanged. Explain any remaining scope concerns; do not create/edit an agent yet.

## 3. State the native contracts accurately

Use a compact table: **claim → actual source/test → established guarantee → remaining limitation**.
- Readiness: `projects/resources.ts:35` admits `searchDestination:true` even with `embedded:false`. Distinguish selectable/lazily provisionable, extraction/preview status, indexing status and genuinely searchable. Trace no-text/failed extraction and UI status meanings; full input bytes alone do not prove complete extraction.
- Identity/citations: `canonicalResourceVersion` hashes metadata state, not source bytes. Establish whether uploads enforce immutable file-ID→bytes, rather than assuming client UUID uniqueness. `rag/search.ts:124-149` produces page references only when the loader supplies valid numeric metadata. State exactly what PDF versus DOCX citations can promise; no invented DOCX pages/spans.
- Authority: role permission **keys** alone do not prove allowed values. Check non-secret effective FILE_SEARCH/FILE_CITATIONS booleans through the existing gate logic; distinguish current ADMIN from a normal USER. No new accounts/tokens/live authorization probes.

## 4. Make the embedding prerequisite actionable without calling it

Provide at most2 realistic compatible paths: configured-provider validation, and one viable local/self-hosted alternative if supported. For each: exact pinned-image implementation + **installed** required packages (not just the config enum), endpoint/runtime requirement, model/dimension requirement, privacy/cost boundary and needed approval. Do not claim a local backend is already available if it would need a new service/model download.

Read schema/index **metadata**, not document content: an empty embedding table does not prove an unrestricted vector column/index. State actual declared dimensions/index constraints and whether a provider change needs DDL even with0 rows. No reindex/migration/model download/key access/API calls. Do not invoke an embedder or import the RAG server to discover capabilities.

## Finish / stop

- End with one corrected native-first slice: what configuration/code is genuinely necessary, what remains unproven, and the exact smallest next check. Do not automatically carry all4 original “gaps” forward as required patches.
- Recommend future functional validation through the normal authenticated app lifecycle, with synthetic documents and an approved provider/budget. A direct `/embed` call with an invented owner/file ID can leave orphan rows and does not prove upload→Project→citations. No such call is authorized now.
- Existing focused tests or private fake/in-memory checks may support claims; no new repository product/test code, credentials, uploads, index writes, service/provider changes or inference. No generic security audit or new RAG framework. If evidence is missing, name the exact missing contract/check rather than guessing.
- Update `NEXT.md`/`HANDOFF.md` to D1 delivered, link the revised report and stop for coordinator review. Return its path plus a few factual corrections. No additional routine approval is needed for this read-only revision.
