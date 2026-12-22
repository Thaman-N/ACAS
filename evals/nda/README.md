# NDA workflow baseline

**Completed baseline:** [RESULTS.md](RESULTS.md) — all18 Qwen rule decisions correct, but helper compatibility and final-artifact version provenance need work. **Later manual Nemotron flow:** [NEMOTRON.md](NEMOTRON.md) — one NDA03 UI run passed exact final Word→PDF identity; the context fallback was corrected afterward. Different conditions: do not merge those into one benchmark or treat the earlier counterexample as fixed. Local synthetic deliverables are in ignored `artifacts/`.

A **three-document, developer-authored synthetic evaluation** of the existing ACAS workflow. Not a standardized benchmark, lawyer-reviewed corpus, legal advice, or a production-accuracy claim. No external dataset was downloaded. Original fixture text was created for ACAS; repository licensing applies, with no third-party contract content imported.

## What is frozen

- `cases.json`: complete source clauses for three neutral-ID contracts.
- `playbook.md`: six explicit requirements for Orion, the disclosing party.
- `expected.json`: **grader-only** policy labels and required evidence clauses. Never upload it or the checker to the review agent.
- `prompt.md`: common review instructions, followed by the playbook and the case ID.
- `build.js`: small fixture builder using sandbox-installed `docx@9.18.0`; it refuses to overwrite existing files.
- `check.py`, `test_check.py`: standard-library offline scoring and integrity counterexamples.

The cases deliberately cover a no-change control, direct policy conflicts and cross-clause overrides. They share a template and are tiny: excellent for debugging the workflow, **not** evidence of generalization. The answer key was frozen before model runs. No-change controls are scored for false positives; an abstention is not a correct negative. Gold issues: 9 across 18 rule decisions. That label is for human evaluators only.

## Run/check

Generate fixtures in the existing authenticated code sandbox, not by installing a new host document engine:

```sh
node build.js cases.json /mnt/data/nda-inputs
```

Use a separate preparation conversation. Independently compare generated DOCX text with `cases.json` before evaluation. For each scored case use a fresh conversation/private agent containing only its own input, the common prompt and playbook. Never attach the answer key, other cases, earlier results or score code. Read the actual DOCX; do not substitute its plaintext in the review prompt.

Review outputs are `CASE-review.json`, `CASE-redline.docx`, `CASE-accepted.docx`. After actual Word-file publication, a follow-up requests native `render_document` on the **accepted** copy; the PDF is not an ambiguous redline view. Download real persisted attachments through authenticated LibreChat routes, not sandbox temporary URLs.

```sh
python3 -m unittest discover -s evals/nda -v
python3 evals/nda/check.py nda-01 \
  path/nda-01-review.json path/nda-01.docx \
  path/nda-01-redline.docx path/nda-01-accepted.docx
```

Checker exit0 means six correct decisions, exact source quotes (whitespace normalized), required evidence clauses and Word-view integrity all pass. A nonzero result is not automatically a harness defect: retain/report model failures. Uncertain verdicts count as incorrect in accuracy, are separately reported, and are not silently added to the confusion matrix as passes. Invalid/missing schema is a workflow failure, not a zero-finding success.

Rejecting all tracked revisions must recover the original main-document text; accepting them must match the accepted copy, which must have no pending revisions. The no-change control requires byte-identical copies. This check does **not** establish full OOXML conformance, preserve every possible formatting/header/table edge case, or establish that a quote entails the rationale. The installed skill's validator and actual rendering supplement it. Clause IDs and full literal sentences support independent manual review. Check redline semantic adequacy separately against the playbook; do not use the model's own self-assessment as the answer key.

Separately verify the exact DOCX bytes selected by the native render call against the final accepted deliverable; equal accepted text is insufficient when an older same-name snapshot still contains revisions. The recorded nda-03 run is a counterexample: all offline Word checks and PDF text checks pass, but native-input byte identity fails. Use the actual persisted assistant attachment references and their canonical authenticated download routes, not just a filename match in the file list. Reject SPA HTML masquerading as HTTP200 file data.

Record first-pass results, wall time, actual tool calls, attachment persistence, PDF page/text checks and inspected images. No silent retries or prompt tuning into reported first-pass results. Any later diagnostic run is labeled separately. Private auth, raw chats and scoped handles belong under `/home/thaman/.cache/acas-nda-eval` (0700/0600), never here. Generated local files may be placed in ignored `artifacts/`. Only explicitly selected synthetic artifacts/aggregate observations belong in a public report. Do not use or modify the original user's credentials/data.

## Dataset shortlist: match the evaluation question

Primary documentation checked on 2026-12-20; counts are descriptive, not imported assets or an independent audit of every record/license.

| Resource | What it actually tests/supplies | ACAS decision |
| --- | --- | --- |
| [MAUD](https://www.atticusprojectai.org/maud/) / [paper](https://arxiv.org/abs/2301.00876) | 152 M&A merger agreements, 92 deal-point questions, 47K+ annotations; dataset described as CC BY4.0. | Later cross-clause M&A understanding, not this NDA editing key. |
| [ACORD](https://github.com/The-Atticus-Project/acord) / [paper](https://aclanthology.org/2025.acl-long.1206/) | 114 queries and 126K+ expert-rated query–clause pairs, not 126K contracts or redlines. | Later clause retrieval/reranker evaluation, not negotiation correctness. README/dataset page say CC BY4.0 while top-level LICENSE says MIT; clarify applicable terms before reuse. |
| [CourtListener/RECAP](https://www.courtlistener.com/recap/) | Court opinions plus a separate PACER docket/document archive; scale/coverage change. | Later case-law research, citation and document-ingestion work. Not an NDA playbook/redline answer key; do not download millions of documents without a task. |
| [Pile of Law](https://github.com/Breakend/PileOfLaw) / [card](https://huggingface.co/datasets/pile-of-law/pile-of-law/blob/main/README.md) | Roughly256GB of mixed legal/administrative text, not gold negotiation edits. Dataset card lists CC BY-NC-SA4.0; source-specific terms need care. | Defer broad corpus acquisition/training. Size is not an evaluation criterion. |
| [LegalBench](https://github.com/HazyResearch/legalbench) | Collection of task-specific legal-reasoning tests; individual source/task licenses apply. Includes binary NDA interpretation adaptations of ContractNLI. | Later targeted held-out tasks. It does not by itself validate retrieval grounding, tool security or Word editing. |
| [ContractNLI](https://stanfordnlp.github.io/contract-nli/) / [paper](https://aclanthology.org/2021.findings-emnlp.164/) | 607 NDAs, 17 fixed hypotheses, entailment/contradiction/not-mentioned plus evidence spans; CC BY4.0. | Closest later dataset for real NDA interpretation/evidence. Still needs a separate party-specific playbook and lawyer-reviewed editing rubric for redlining. |

If adopting any real subset later, pin its revision, retain attribution/license/modification records, split by source document rather than leaking clauses across train/test, and keep held-out data out of prompt tuning. Public benchmark contamination remains possible with pretrained models. No dataset above proves that the **harness** “understands”: model reasoning, retrieval, citations, authorization, editing and delivery require distinct checks.
