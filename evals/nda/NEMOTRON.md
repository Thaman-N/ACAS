# Nemotron manual UI flow — 2026-12-21

**This single synthetic case passed the Word → final-version native PDF check.** It does not establish general legal accuracy or fix every publication/version-selection path exposed by the earlier Qwen baseline.

## What ran

The user selected the existing ACAS Documents agent, changed its provider/model to OpenRouter / `nvidia/nemotron-3.5-super-vl:free`, and uploaded the prepared `nda-03.docx`, playbook and prompt. Actual saved agent settings confirm both execute_code and render_document enabled. The user submitted the review, then a separate native-render request in the same browser conversation. No operator-generated login/session or extra model rerun was used for this verification.

This differs from the earlier controlled Qwen run: it used the user's existing agent/account, attached instructions, a more explicit final-version preview request and the agent's4096 output-token cap. It is a manual product-flow diagnostic, **not** an apples-to-apples model benchmark.

## Independent checks

| Check | Result |
| --- | --- |
| Uploaded original versus frozen NDA03 | Byte-identical |
| Six policy decisions | 6/6 correct:3TP,3TN, no FP/FN/abstentions |
| Required literal base/override evidence | PASS |
| Final redline |3 actual tracked deletions; rejecting recovers original |
| Final accepted copy |0 pending revisions; correct C11 override removal |
| Word package preservation | Both retain all17 members; only `word/document.xml` changed |
| Real validator output | `All validations PASSED!` |
| Final JSON/Word publication | All3 have owned metadata, non-expiring local attachments and physical primary bytes |
| Native render calls | Exactly1 |
| Selected render file ID | Exact final accepted ID recorded before rendering |
| Native-input bytes | Identical to final accepted copy;0 pending revisions |
| PDF | Valid signature/EOF,2pages, complete normalized text matches accepted Word |
| Page images | Both inspected: readable, no clipped content; fixture signature lines wrap |

The model's final text claimed6 deletion elements; exact XML inspection found3. The files, rather than the model's self-report, are the verification source.

The imported `accept_changes.py` still cannot run in this sandbox because it requires LibreOffice/its IPC shim (the first error mentions gcc). The model transparently used a simple XML fallback. This sample only exercises ordinary insert/delete revisions; arbitrary Word revisions, layouts and tracked paragraph/move operations remain unverified. No compiler/Office installation, network relaxation or persistent custom acceptance engine was added.

Opening the PDF in another browser tab is viewer/link behaviour, not evidence of a failed conversion. The file and its source identity were checked independently; no inline-viewer feature was implemented.

## Context configuration correction after the run

The observed small context was a setup oversight, not a user mistake. OpenRouter had `models.fetch:false` and no static Nemotron token metadata. With no explicit agent context setting, the application used its32000-token fallback; subtracting4096 output tokens and5% reserve gives **26509 usable tokens**. The completed flow above ran under that old setup.

After the user requested at least256k:
- Public OpenRouter endpoint metadata confirmed **1000000 total context**,868928 maximum prompt tokens and131072 maximum completion tokens.
- The YAML now declares Nemotron's actual1000000 context and zero free-model prompt/completion rates. The curated model list remains static; no broad model fetching was enabled.
- The existing versioned `updateAgent` method, scoped to the verified owner/agent/model, set `model_parameters.maxContextTokens` to **262144**. Other parameters,4096 output cap, tools, instructions, provider and model were asserted unchanged; no raw database write or fabricated login was used.
- Deployed schema and real token-config resolver checks pass; saved agent state confirms262144; API restarted without rebuilding. This applies to subsequent turns. Previously compacted history and old usage-meter events are not retroactively reconstructed. Refresh the browser before further edits to avoid saving stale form state.

No additional inference was issued to verify this configuration-only correction; the next real turn can confirm its live context-usage event. The earlier Qwen wrong-version counterexample remains valid: one passing manual run is not a general regression fix.

## Evidence and limits

Selected synthetic outputs are in ignored `evals/nda/artifacts/nemotron-result/`; `cmp` of its native input and accepted DOCX exits0. The separate `manual-nemotron/` input folder remains free of answers/outputs. Exported files were checked for key markers and private principal identifiers.

Private scoped evidence: `/home/thaman/.cache/acas-nemotron-flow/` (0700/files0600), including the before-render hash/ID proof, actual message/tool records, Word/package checks, PDF proof and context-update record. No raw scoped IDs, API keys or sessions are included here. The user's real account/thread/files are preserved, not cleaned as disposable fixtures.

Self-review only; no independent lawyer or fresh reviewer. No broad datasets, new app code/dependencies, full backend-suite or Lighthouse rerun, commits or pushes. This was read-only flow inspection plus the explicitly requested configuration/agent-context correction; no application query/UI code changed.
