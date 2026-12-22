# NDA workflow baseline — 2026-12-20

**Outcome: policy/revision checks passed; end-to-end version provenance did not fully pass.** Three synthetic, closely related contracts are sufficient to expose workflow gaps, not to establish real-world legal accuracy.

## Frozen setup

- Existing deployed ACAS/LibreChat image `sha256:8af09d894b671d1b8b6e7a4bb2977ea82f3c94b44af8628c221599778f6d9e74`; model `qwen-27b-daslab`, Qwen Local, temperature0.2, max_tokens12288, private-agent recursion_limit30.
- Original synthetic cases and six-rule Orion/disclosing-party playbook; key/prompt/builder hashes frozen before model execution. No external datasets or training, and no custom RAG/new product code/dependencies.
- Separate ordinary USER/private preparation agent; three generated DOCXs independently downloaded and checked against all36 source clauses. Each scored case had a fresh private agent/conversation with only its own DOCX and the same prompt/playbook. The answer key/checker never entered those model contexts.
- One review invocation per case, plus one native-preview follow-up each. In-turn tool failures/self-repairs are retained, not hidden. No external legal-review reruns or prompt tuning. Native case2 preview was requested later, after correcting an observer's handling of multiple published versions; its legal review was not rerun.

## Results

| Case | Policy key | Decisions correct | Final Word integrity | Review time | Native preview time | Review tool calls |
| --- | --- | --- | --- | --- | --- | --- |
| nda-01 | No issues | 6/6; zero false positives | Both copies byte-identical; 0 revision nodes |118.27s|12.39s|10|
| nda-02 | R1–R6 | 6/6 | Rejected view recovers source; clean accepted copy; 11 tracked nodes |375.44s|37.36s|14|
| nda-03 | R1, R4, R5 overridden by C11 | 6/6 | Rejected view recovers source; clean accepted copy; 1 tracked deletion |128.58s|15.49s|12|

Totals: **9 true positives, 9 true negatives, 0 false positives, 0 false negatives, 0 abstentions**, over18 fixed decisions. Literal quotes matched their declared original source clauses (whitespace normalized), including both base and operative override for the three cross-clause issues. Citation matching alone is not entailment; the author separately inspected reasoning and final edits against the six policies. This is not an independent lawyer review.

Manual edit review: nda-02 constrains use, recipients, compelled disclosure, return/retention and survival and deletes Orion's noncompetition restraint; nda-03 deletes the three contrary C11 override sentences while preserving its amendment sentence. Unrelated clauses and party/Purpose/law/signature text were retained. Minor layout debt: nda-02 leaves the C10 heading/label after deleting its restraint; signature lines wrap in the fixture layout.

All three native calls returned actual authenticated-download PDFs, two pages each. Signatures/EOF, complete normalized accepted-view text and all six rendered page images were independently checked. No clipped content was seen. **Exact native-input identity passed only2/3:** see the counterexample below. A visually correct PDF is not sufficient proof that the final intended Word version was rendered.

## Important findings — not silently fixed

### 1. Wrong-version native input, despite correct visible PDF

For nda-03 the native renderer received an earlier same-name `nda-03-accepted.docx` snapshot containing **one pending tracked deletion**, not the final accepted DOCX containing no revisions. Both have the same accepted text, and LibreOffice's PDF output matched that text, so text/image checks alone would have missed it.

- Final accepted DOCX SHA-256: `e0fe84a05cd92e24710f1da275371040f449020b8b5b9c62754bf71740b83f10`.
- Actual native-input DOCX SHA-256: `bf0b62415207cce26ff6db95176ac4ae05c275e4a9b7fec3aa5141de170d9b01`.
- Actual native tool arguments were used to download the selected input through the normal authenticated file-ID route; no ID was supplied to Qwen in the preview prompt.
- nda-01/02 native inputs matched their final accepted bytes and contained no revisions. All three previews used exactly one native render call; no alternative PDF conversion was substituted.

This demonstrates a **final-artifact/publication/version-selection gap** in the complete agent workflow, not an authorization bypass or evidence that the converter changed its requested bytes. The adapter rendered the ID selected by the agent. Trace publication readiness and the candidate file context before choosing a product fix; the exact internal root cause is not yet established.

Local counterexample (exit1 is expected):

```sh
cmp -s evals/nda/artifacts/nda-03/nda-03-accepted.docx \
       evals/nda/artifacts/nda-03/nda-03-native-input.docx
```

### 2. Acceptance helper incompatible with the sandbox

Both editing cases tried the imported skill's `accept_changes.py`; it failed and Qwen fell back to direct XML acceptance. Independent rejected/accepted-view checks passed for these simple insertion/deletion-only documents, but **the requested helper-based acceptance protocol did not pass**. It must not be described as universally supported tracked-change acceptance.

The immediate error concerned missing `gcc`, but the helper actually requires in-sandbox LibreOffice and its IPC shim. ACAS deliberately keeps LibreOffice in the isolated external renderer. Installing a compiler alone would not solve that architectural mismatch, and sandbox/socket restrictions were not relaxed. No persistent custom acceptance engine was added.

### 3. Intermediate snapshots and publication readiness matter

Both editing turns emitted intermediate XML/Word snapshots. In nda-02, the actual validator first reported new schema errors and failure to recover the original text; Qwen repaired that markup in the same original invocation, after which the validator reported all checks passed. No external retry hid that failure. The case2 observer initially rejected duplicate filenames; correct observation uses the final persisted assistant attachments/latest version, never whichever version obtains the highest score. Raw filenames are not reliable final-artifact identifiers.

At the later capture, all nine requested review/Word files were genuinely downloadable, but nda-03's final accepted copy and review JSON still used **expiring authenticated CodeAPI proxy links** rather than durable file-ID attachments. The same-name durable accepted snapshot was the older revision-bearing version. Thus durable-final-delivery also does not receive an unqualified pass. Do not equate an attachment-shaped event, a recovery snapshot, and a confirmed final durable file.

Observer corrections did not modify model outputs or product code: the file list alone omitted some actual final attachments; local `/uploads/...` paths can return SPA HTML, so their canonical authenticated download routes must be used. Proxy links were used only for the actual expiring attachments and were same-origin/authenticated. Selected downloads were ZIP/JSON checked, not accepted merely because HTTP returned200. Original observer errors and transcripts remain in private evidence.

## Reproduce and inspect

See [README.md](README.md), the frozen [playbook](playbook.md) and [prompt](prompt.md). Run all six offline tests:

```sh
python3 -m unittest discover -s evals/nda -v
```

Selected **synthetic only** local artifacts are under ignored `evals/nda/artifacts/`: three originals, actual final review JSON/redlined/accepted Word files, native PDFs, page images, score files, hashes and the nda-03 mismatched native input. They were scanned for the fixture's credentials/principal identifiers before export. They are local generated evidence, not automatically included in a future Git push. PDF/ZIP hashes are run snapshots, not deterministic-generation guarantees.

Private raw evidence/auth/collector scripts: `/home/thaman/.cache/acas-nda-eval/` (0700/0600). No raw sessions, tokens or scoped CodeAPI handles belong in public results. The input/key/playbook/prompt/builder hashes remained unchanged throughout. The standard-library checker passed its six focused tests; the overall workflow findings above remain open. Source/self-review only: no fresh independent reviewer was available.

## Cleanup and next action

The ordinary fixture account was deleted through normal authenticated self-deletion (HTTP200); its previous login then returned401. Independent checks found zero fixture users/File records/agents/active skills. No NDA artifact or image files remain in its app upload/image directories. Original user/25 file-record projections and both known original Office hashes are unchanged; app/CodeAPI/model/internal renderer health all200. Credentials were removed from the saved fixture state.

One imported DOCX **skill tombstone and60 public resource blobs remain** under upstream's separate, default-off `skillDeletion.finalizationEnabled` rollout gate. Every remaining blob independently hashes to an existing public skill resource; no NDA content remains among them. That gate requires verifying all Skill-file writers use upload intents; it was not enabled/bypassed merely to erase fixtures. This is deferred skill cleanup, not an active test account or a claim of full physical erasure. Shared CodeAPI caches likewise retain their existing expiry policy.

**Recommended next work:** fix and regression-test final-artifact readiness/version selection and agree a sandbox-compatible acceptance path before scaling this demo. Then sample real held-out ContractNLI NDAs for interpretation/evidence under its license; add a separately lawyer-reviewed editing rubric if making legal-quality claims. MAUD/ACORD/CourtListener/Pile of Law answer different future questions—downloading them now would not fix the observed workflow failures.
