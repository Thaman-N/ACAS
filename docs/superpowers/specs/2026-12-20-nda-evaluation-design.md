# Small NDA workflow evaluation

User approved proceeding with the proposed three-document NDA review demo and permitted a few documents instead of downloading full datasets. Execution is delegated inline; no further design interview is needed.

## Intent and approaches

Prove the existing local product can review an NDA against explicit instructions, cite its source, preserve Word tracked changes, and deliver an accepted-changes PDF. This is a workflow baseline for the engineering portfolio, not legal advice or a standardized/generalization benchmark.

Use three original synthetic NDAs: an in-policy negative control, six direct policy violations, and three cross-clause override violations. Neutral case IDs do not reveal labels. Prefer this to MAUD (different contract domain), ACORD (retrieval rather than redlining), or importing broad corpora without an evaluation question. ContractNLI is a later candidate for real NDA interpretation/evidence evaluation. No external dataset is downloaded or relicensed.

## Inputs and outputs

`evals/nda/` holds source cases, a six-rule disclosing-party playbook, a separate answer key, the review prompt, a tiny docx-js fixture builder and a standard-library Python checker/tests. The answer key and scorer never enter model prompts, uploads or sandbox mounts. Source text and build instructions may go through a separate preparation conversation; each scored case gets a fresh conversation and only its own DOCX plus the common playbook/instructions.

Each review produces six explicit rule verdicts with exact clause quotes, a tracked-changes DOCX, and an accepted-changes DOCX. A follow-up uses native `render_document` on the published accepted copy for the PDF; do not render a potentially ambiguous redline view. The negative control must not acquire invented edits. The checker verifies decision counts against the fixed key, exact-quote/source-clause integrity, original/rejected and accepted Word views. Citation presence is not proof of semantic support; redline adequacy is manually assessed against the playbook, never graded solely by an LLM.

## Boundaries and verification

No app/backend/UI changes, dependency installation, lock changes, builds, new storage/RAG framework, relaxed ACLs/networking, commits or pushes. Reuse installed sandbox `docx`, Office skill helpers, existing CodeAPI, native renderer and normal LibreChat auth/file publication. Small new checker logic gets a failing test before implementation; all owning evaluation tests run. Use a separate ordinary USER/private agent, retain private auth/evidence under `/home/thaman/.cache/acas-nda-eval` (0700/0600), and delete only that fixture through normal account erasure after downloading evidence. Original account/data untouched.

Record first-pass failures, latency and tool calls; do not tune prompts or repeat failed cases into a claimed first-pass success. An explicitly labeled diagnostic rerun is allowed, not pooled. Independently inspect ZIP/XML, actual authenticated downloads, PDF text/page count and rendered page images. Public results may include synthetic inputs/outputs but never tokens, credentials, opaque CodeAPI handles or raw private sessions. Self-review only if no independent reviewer tool is available. Synthetic fixtures are developer-authored, not lawyer-reviewed; no claim of production legal accuracy or broad benchmark performance.
