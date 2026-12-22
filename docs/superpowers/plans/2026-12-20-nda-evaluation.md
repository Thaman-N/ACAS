# Small NDA Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Produce a reproducible three-document legal workflow baseline using the running ACAS agent, without building another product subsystem.

**Architecture:** Static original cases/playbook and separate gold labels; installed sandbox docx-js creates fixtures. Existing LibreChat auth/uploads/agent chats/CodeAPI/native renderer run the workflow. A small offline Python checker validates rule decisions, literal source evidence and tracked-change views; semantic editing adequacy receives explicit manual review.

**Tech Stack:** Existing LibreChat/Qwen/CodeAPI/Gotenberg, sandbox docx9.18.0 and Office helpers; Python standard library for local checks, existing requests for the private live driver.

**Spec:** `docs/superpowers/specs/2026-12-20-nda-evaluation-design.md`

## Global Constraints

- Three neutral-ID, original synthetic NDAs and six explicit disclosing-party rules; fixed key before runs, never model-visible.
- No product source/config/dependency/lock changes, builds, commits, pushes, new RAG/storage or relaxed authorization/isolation.
- Fresh per-case conversations; negative control has zero policy-required edits. Accepted Word copy is the native PDF input.
- Private auth/evidence outside repository in `/home/thaman/.cache/acas-nda-eval`, 0700/0600. Cleanup only the disposable account after copying synthetic outputs.
- Report original failures and diagnostic reruns separately; no standard-benchmark or legal-certification claim.

## Review Focus

- False positives on the clean control must be counted, not rewarded as productive edits.
- Cross-clause overrides must use the operative exception and base clause, not quote the reassuring base alone.
- Missing/unknown/duplicate rule decisions must not turn into correct negatives.
- Invented quotes or untracked edits must fail artifact integrity even if verdicts happen to match.
- Missing publication, malformed ZIP/XML, truncated model runs or absent PDFs are workflow failures, not successful generation.

## Task 1 — Frozen fixtures and checked offline scorer

Files: create `evals/nda/{cases.json,expected.json,playbook.md,prompt.md,build.js,check.py,test_check.py,README.md,.gitignore}`.
Interfaces: cases contain `id`, `title`, `clauses` (ID to text); expected maps each case to issue rule IDs and required cross-clause evidence. Checker consumes one case, review JSON and three DOCX paths; outputs confusion counts and evidence/revision integrity. Builder takes cases JSON and output directory, publishes one neutral-ID DOCX per case, refuses overwrites.

- [x] Frozen six rules and three cases/answer key; provenance, dataset-source notes and limitation statements in `evals/nda/README.md`. Private `frozen-input-hashes.json` records cases/key/playbook/prompt/builder hashes before any model run.
- [x] Checker tests written first, observed RED (checker absent), then GREEN: six focused tests cover false-positive control, missing/duplicate/unknown decisions, uncertain verdicts, fabricated/omitted override evidence, revision views/untracked edits, byte-identical control, wrong source and ZIP/XML limits.
- [x] Implemented minimal standard-library checker and sandbox-installed docx builder. All six owning tests PASS. Separate real Qwen preparation run generated/published three DOCXs; independent authenticated downloads, ZIP checks and all36 literal clause comparisons PASS. No scored case has received the answer key.

## Task 2 — Actual Qwen baseline and documented evidence

Files: private live driver/auth/logs and downloaded synthetic artifacts outside repo; create public `evals/nda/RESULTS.md`, update `README.md`/`HANDOFF.md`.
Interfaces: Task1 cases/build script generate validated DOCX; review output uses the exact schema in prompt; native render consumes actually published accepted DOCX. Public results include checks, manual edit adequacy, elapsed time and tool-call counts.

- [x] Ordinary fixture USER registered/logged in; private preparation agent has execute_code+render_document. Original imported skills are private to the original owner, so the fixture imported its own copy of the existing Apache-licensed DOCX skill/resources through normal `/api/skills/import`, preserving notices without changing original ACLs. Input preparation/validation complete. Each scored case uses a separate private agent/conversation and only its own re-uploaded DOCX.
- [x] Three fresh-agent/conversation review invocations, one native-preview follow-up each, same frozen prompt/playbook/key throughout. Actual final deliverables downloaded/graded. All18 decisions correct (9TP/9TN, no FP/FN/abstentions); all evidence/rejected/accepted Word checks pass. No model legal-review reruns; in-turn tool repairs retained.
- [x] Actual attachment downloads, Word views and all three native inputs independently checked. All PDFs2pages, signature/EOF/text correct, all6 page images inspected. **Workflow not all-green:** nda-03 native input was an older same-name snapshot with1 pending deletion, not the final clean accepted bytes; visible PDF text still matched. nda-03 final JSON/accepted outputs remained expiring CodeAPI links at capture. Both editing runs needed XML fallback because the imported acceptance helper requires unavailable in-sandbox LibreOffice/gcc. No sandbox relaxation/product fix.
- [x] Separate self-review (no subagent tool), six owning tests PASS; public report `evals/nda/RESULTS.md` and ignored synthetic `artifacts/` export scanned for private credentials/principals. Normal account erasure HTTP200 and old token401; fixture user/File rows/agents/active skills0. Original user/25 file projections/two Office hashes unchanged; app/CodeAPI/model/internal renderer200. One hidden imported-skill tombstone +60 known-public resource blobs remain behind existing default-off Skill-writer finalization gate; no force cleanup. Private credentials removed from disposed session state.

## Execution ledger

- User's “Go for it” delegates execution; no subagent tool available. Existing dirty `v1` is preserved (no worktree/commit manipulation). This is a separate evaluation deliverable, not app code; unchanged upstream backend suites need not be rerun.
- Pre-flight: Task2 consumes Task1 fixture/schema/checker interfaces; no conflict found. Prior cleanup is complete; native render and CodeAPI are healthy. No host Office-generation dependency exists, so use the already installed sandbox docx library, not a new host package.
- Task1 complete: six owning checks PASS; real sandbox builder and all36 source-clause assertions PASS. Private evidence/client scripts at `/home/thaman/.cache/acas-nda-eval`; credentials were only in mode0600 `session.json` and are now removed after disposal; never print/copy private sessions. Preparation took16.8s; no scored legal decisions were requested there.
- Preparation client corrections (before any scored run): use builtin `open(..., opener=...)`, not `Path.open`; normal upload field is `file_id`, not `temp_file_id`; legitimate published CodeAPI filenames may include a relative directory, so local download uses a safe leaf name and exclusive create, never a relative output path. Product source/auth unchanged. Builder output files were downloaded from the existing preparation run, not regenerated.
- Task2 execution record (finished): private `run-cases.py` launched once; all seven model phases completed. `cases.log`, original `baseline-summary.json` observer failures and per-case transcripts remain. Correct complete scores are in `delivered-scores.json`; `pdf-verification.json` preserves the native-input mismatch. Session is disposed and credentials removed; DO NOT rerun the old driver. Fresh per-case private agents prevented carrying preparation's all-case resources into scored contexts.
- Final review timings: nda-01 review118.27s/preview12.39s/10 tools; nda-02 375.44s/37.36s/14 tools; nda-03 128.58s/15.49s/12 tools. First-pass legal reviews were never rerun. Word revisions0/11/1. All6 PDF pages visually readable/no clipping; minor signature-line wrap and empty C10 label in nda-02 are deferred layout debt.
- Observer corrections: file-list snapshots are not the full final attachment set; duplicate filenames can refer to successive versions. Corrected observation uses final persisted assistant attachments (last version), authenticated canonical file-ID downloads for local URLs, and actual same-origin proxy downloads for expiring attachments. `/uploads/...` can return SPA HTML, so HTTP200 alone is not file validation. Preserved original `baseline-summary.json` collector errors; canonical complete scores are `delivered-scores.json`. No output bytes or grading rules were modified to obtain scores.
- Reproduced product gap: downloaded the exact `file_id` passed to each real native call. Inputs match final accepted bytes for nda-01/02; nda-03 differs and still has1 revision node. SHA evidence and `cmp` counterexample recorded publicly; actual PDF accepted text matches all3. Do not call the workflow fully passed or conflate this with earlier resolved renderer admission/proxy/publication-text fixes.
- Existing helper source confirms LibreOffice requirement; adding gcc alone would not solve sandbox incompatibility. This plan records failures rather than rewriting product integration. Next focused work is publication/final-version identity plus an agreed compatible acceptance path, not a large dataset download.
- Final review: self-review (no independent subagent available). New checker bounded ZIP/XML, strict6-decision validation, false-positive/uncertainty handling and revision-view limits reviewed; six owning tests pass. Main-document-only revision processing is explicitly marked `shortcut:`; general OOXML/legal correctness is not claimed. No app/SDK/full-suite rerun because none of that source changed.
- Cleanup: `final-cleanup-check.json` proves normal HTTP200 account erasure, prior token401, zero user/File rows/agents/active skills and no NDA/image remnants. One imported-skill tombstone and60 blobs remain; each blob hash matches existing public DOCX skill resources. `skillDeletion.finalizationEnabled` defaults false and requires a separate all-writer upload-intent audit. Do not enable/bypass it simply for cleanup. Original data unchanged; private session marked disposed and password/token/cookies removed.
