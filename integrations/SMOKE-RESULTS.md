# Extension smoke-test results

These are real tests through the running LibreChat **ACAS Documents** agent using the local `qwen-27b-daslab` model. They test integration, not legal accuracy. No custom retrieval pipeline was built.

**Reviewed fix-pass update (2026-12-20):** see [RENDER-REVIEW.md](RENDER-REVIEW.md). The three capability/transport/publication-text findings and renderer lint are resolved and deployed; full owning API/Express suites, typecheck/lint and Lighthouse pass. Fresh ordinary-user Qwen runs pass DOCX same-turn inspection, next-turn exact hash/PNG, PPTX durable attachments/authenticated downloads, and second-user access denial with no renderer request. Positive PDFs were independently parsed/text/page checked and the new PNG visually inspected. Separate cleanup hit upstream's retained-file upgraded-reader guard; no policy bypass, full production/fidelity or erasure sign-off is claimed.

## Standalone rendering compatibility and visual QA — PASS

Official Gotenberg **9.16.0**, LibreOffice **26.8.3.1**, separate internal-network test container. Host API requests disable environment HTTP proxies. This is converter validation, not an agent tool integration.

- Both downloaded DOCX files → HTTP 200 `application/pdf`, verified PDF bytes; exactly one A4 page each. Extracted text contains the correct original/edited marker, excludes the opposite marker, and preserves Clause/Days/Payment/30.
- Existing PPTX recovered by its exact previously recorded 16406-byte hash (not regenerated) → HTTP 200 PDF, two 16:9 pages. Expected titles and synthetic-data text preserved.
- Rendered all four PDF pages to 120-DPI PNGs and actually inspected them: Word markers/table readable and aligned; PowerPoint rounded Input/Process/Output boxes/arrows and Round Trip oval visible. No visible overlap or clipping in these fixtures.

PDF/text/PNG evidence and `verification.json`: `/tmp/acas-document-results/rendered/`. Detailed API contract, output hashes, version pin and deployment boundary: [RENDERING-SMOKE.md](RENDERING-SMOKE.md). Original loopback publication failed because Docker does not publish ports for internal-only containers; preserved isolation and used private container IP:3000 instead. No runner policy changes.

Not established: arbitrary-document layout fidelity, Microsoft Office pixel parity, or agent-triggered rendering/file delivery. These require separate integration/workload tests.

## Published-file cross-turn continuity — PASS

After the successful Word edit, sent a new user turn in the same conversation (`17d4fe93-2041-417c-95e2-cbe2d7fc4571`), with no explicit reattachment, file recreation, or retry. One actual bash call confirmed both `/mnt/data/acas-original.docx` and `/mnt/data/acas-edited.docx` exist and match their independently downloaded hashes below. Edited ZIP CRC and expected marker pass. Actual stdout ends `ACAS_AUTOMATIC_CROSS_TURN_PASS`.

Evidence: private `/tmp/acas-office-cross-turn-{run,events,messages}.json`. This establishes automatic carryover of these **published DOCX outputs**, not every raw scratch file/process state. The separate rendering spike now passes as recorded above; agent integration remains separate.

## Latest live round-trip — PASS after gateway rebuild

Conversation **`17d4fe93-2041-417c-95e2-cbe2d7fc4571`**, via the existing ACAS Documents agent:

1. First bash call creates DOCX using npm docx, hashes/unpacks it: `ACAS_OFFICE_STAGE1_OK 17 members 5 relationship parts`; **19 persisted files, no upload warning**. Pandoc 3.1.11.1 and zip 3.0 also execute.
2. A distinct bash call in the same agent turn reads the persisted files without re-extraction: `MISSING_PARTS []`; all original member hashes match. Edits the marker paragraph and repacks: `ACAS_OFFICE_ROUNDTRIP_OK 17 members`. No retries or package repair.
3. Independently downloaded both published DOCX files through the authenticated file-download endpoint and checked actual bytes, not agent claims or HTML links.

| Download | Bytes | SHA-256 |
| --- | --- | --- |
| `acas-original.docx` | 9626 | `1b1e9863b1289025acfc6573728876d9ba0c162b4327917a19df1637cd6d70a8` |
| `acas-edited.docx` | 9498 | `8b37fcaca6ab4621ef5cad15034cc7c447543fa481b9a0928d534206111aae32` |

Independent assertions PASS: both ZIP CRC checks; same ZIP member set; 17 file parts / 5 `.rels`; all XML parses; internal relationship targets exist. All members except `word/document.xml` are byte-identical. Text changes exactly from `ACAS_OFFICE_ORIGINAL` to `ACAS_OFFICE_EDIT_OK`; table remains `[[Clause, Days], [Payment, 30]]`.

Evidence: mode-0600 `/tmp/acas-office-roundtrip-{run,events,messages,verification}.json`; samples `/tmp/acas-document-results/acas-{original,edited}.docx` and persisted conversation attachments. This proves a small **two-execution, same-turn** Word edit, not arbitrary fidelity, cross-turn continuity, new redline coverage, or visual layout.

## Earlier live check after runner-only rebuild — blocker resolved

Conversation `9c6f5e99-495b-4413-81c4-34a67f0996bf`, using the existing ACAS Documents agent after a fresh authorized login:

- PASS: npm `docx` created an original DOCX with a paragraph/table. Zipfile inspected 17 members, including 5 `.rels` parts, and wrote a content-hash manifest before extraction.
- PASS: pandoc **3.1.11.1**, Info-ZIP **3.0** execute in the rebuilt guest.
- FAIL: artifact delivery reports **5 of 19 generated files could not be persisted**. The runner's added `.rels` extension was insufficient: the egress gateway independently enforces `BRIDGE_ARTIFACT_EXTENSIONS` from `packages/code/src/protocol.ts`, which still excluded `.rels`.
- Additional second-turn probe could not find its manifest at all. This is a test/session-carryover confound, not proof that the JSON itself failed upload: authenticated downloading of that manifest succeeded. The clean retest must use separate tool calls within one agent turn before testing cross-turn continuity.
- Prepared a one-extension gateway protocol fix and regression: RED then GREEN; protocol 33 pass, gateway 35 pass, full service 1432 pass / 72 skip / 0 fail (5163 assertions). Gateway bundles. No auth, path validation, budgets, ledger, sandbox, or header-bound changes.
- At this checkpoint the gateway rebuild was pending. It has now been deployed and the clean round-trip above passes; no further rebuild is needed.

Evidence: private `/tmp/acas-office-stage{1,2}-{run,events,messages}.json`; tests `/tmp/acas-office-{gateway-red,protocol-green,egress-tests,service-suite}.log`. No credentials copied to docs.

## Results

| Check | Result | Evidence |
| --- | --- | --- |
| CodeAPI health | PASS | `GET http://127.0.0.1:3112/v1/health` returns `OK`. `/health` is not a route. |
| Agent tool execution | PASS | `bash_tool` executed actual Python/Node dependency checks and printed `ACAS_EXECUTION_OK`. |
| Skill loading and resources | PASS | Native `skill` and `read_file` calls load the imported document skills and their scripts. |
| Each skill plus execution | PASS separately | DOCX-only and PPTX-only runs each executed a shell command successfully. |
| Both skills plus execution | PASS after gateway fix | Both actual skills loaded, followed by exactly one `bash_tool` call printing `ACAS_BOTH_SKILLS_OK`; no retries or errors. Earlier HTTP 431 was corrected by the bounded 64 KiB internal gateway setting. |
| Generated-file download | PASS | A generated text file was downloaded through LibreChat’s authenticated `/api/files/download/{userId}/{fileId}` route; its content and snapshot SHA-256 matched. |
| Word creation | PASS, small synthetic sample | `python-docx` generated the requested heading, payment paragraph, and 2×2 table. Original DOCX download independently checked. |
| Word revisions | PASS after package repair, not a general fidelity claim | The final `redlined_verified.docx` contains actual deletion/insertion of 30→60 with author `ACAS Smoke Test`; accepting/rejecting yields the expected two texts. |
| Word skill validator | PASS on final repaired sample | Existing `docx/scripts/office/validate.py --original ... --author "ACAS Smoke Test"` exited 0. Independent archive checks were also required; see below. |
| PowerPoint creation | PASS, small synthetic sample | Existing `pptxgenjs` created two slides; existing skill text extractor and validator passed. Final download hash, relationship parts, and both slide titles/content checked independently. |
| Standalone visual rendering | PASS for synthetic DOCX/PPTX fixtures | Gotenberg/LibreOffice produced 1+1+2 expected PDF pages; content assertions and actual PNG inspection passed. Not wired into the agent or a general fidelity claim. |
| Unpacked Word editing across executions | PASS for latest small two-execution sample | All 17 members, including 5 `.rels`, survived; edited package independently checked without repair. Cross-turn continuity and arbitrary-document fidelity remain unverified. |

## Runtime dependency checks

Actual sandbox checks, not assumed from skill text:

- Python 3.14.4; Node 24.22.1.
- Present: python-docx 1.2.0, python-pptx, lxml, defusedxml, Pillow, npm pptxgenjs, pdftoppm 25.03.0.
- Original stock runner lacked npm docx, pandoc, soffice, and zip. Latest rebuilt-runner check above confirms docx/pandoc/zip now work; soffice remains absent.
- No dependencies were installed inside the sandbox by these tests. Word generation used installed python-docx; packaging used Python’s standard zipfile.

## Word package failure and verified repair

The first Word workflow unpacked a DOCX across several stateless tool executions. Relationship parts were missing in subsequent executions and in two generated redline snapshots. Their ZIPs still opened, and the final XML/redlining validator said PASS, but independently downloading and checking the packages found missing `_rels/.rels`, `word/_rels/document.xml.rels`, and `customXml/_rels/item1.xml.rels`.

The pinned runner’s `api/src/job.ts` output-extension allowlist does not include `.rels`; it does include `.xml` and complete `.docx`/`.pptx` files. This matches the observed loss of loose relationship parts between calls. This is separate from the both-skills 502, now traced to the gateway header-size limit.

The verified repair used existing Python zipfile/lxml facilities in one execution: preserve all members from the original DOCX and replace only `word/document.xml` with the revision-marked XML. Existing skill validation then passed. Independent download checks confirmed:

- All 17 original ZIP members preserved.
- Every member other than `word/document.xml` byte-identical to the original.
- Exactly one tracked deletion `30` and insertion `60`, correct author.
- Accepted view: `Payment is due within 60 days.`
- Rejected view: `Payment is due within 30 days.`
- Original table preserved.
- Revision timestamps obtained from actual current UTC in the repair.

This is evidence that simple Word output/revisions can work with existing components. It is not a production fix for the runner’s artifact filter or proof of arbitrary Word round-trip fidelity. Earlier `redlined.docx` snapshots should not be used.

## PowerPoint test

The model used the imported PPTX skill, installed pptxgenjs, and existing `slide_text.py`, `apply_theme.js`, and `office/validate.py` resources. It corrected generation-side section warnings and reran validation successfully. There were also model-side wrong/malformed tool calls before the successful execution; this was not a clean first-attempt test.

Final downloaded PPTX contains two slides titled `ACAS Integration Test` and `Document Round Trip`, with `Synthetic test data`, native shapes, and intact presentation relationship parts. No rendering test was performed.

## Test conversations

- Execution/dependencies: `2a126744-089a-5f18-8891-f15718dfdfd5`.
- Initial combined document test, failed: `7ac1d6ed-7d7a-5e90-a9ef-e9d89fae1905`.
- Generated text/download: `c40f940d-e58d-538a-9ea5-71a67625af15`.
- DOCX-only echo: `898f6748-e691-55f1-8f25-1a1548f4a68a`.
- PPTX-only echo: `8b93b462-148a-5000-afce-3a3c3d6caebc`.
- Minimal combined-skills failure: `a3a9f372-7d9d-5079-af8e-1f45066f6cec`.
- Combined-skills retest PASS after gateway recreation: `53ed88bd-f25e-5ec3-be15-cebcebe1de85`.
- Word creation and repair: `5dd39d8a-895f-5ca9-ad2b-bcc0695b54c6`.
- PowerPoint: `69c5d7f0-fb52-5235-a90b-a5ef871025f2`.

Downloaded local samples are in `/tmp/acas-document-results/` (temporary, not committed). Conversation attachments are the persisted copies.

| File | Bytes | SHA-256 |
| --- | --- | --- |
| original.docx | 36805 | `345094cec20a24f16c873718f1e184ecccd27fb403b68d0300415d3a24e18f10` |
| redlined_verified.docx | 36884 | `7483c649d700c2b3f75a007e9f70e2e7c8efb1201bc289841c10989a05ee674f` |
| overview.pptx | 16406 | `b5d969dc9aacb7ed6d9b6226a6fec185cbb552a416fd7b7eb250746a11216c12` |

## Both-skills failure: diagnosed header limit

The fresh interpreter logs tie the minimal failing request (117 skill files, 11:35:50 UTC) to runner `fetchSessionMarkers()` failing with `HTTP error loading .dirkeep markers: 431`. Code inspection shows that request sends `X-CodeAPI-Egress-Grant` to the internal egress gateway; its grant carries input-file metadata. The gateway runs Express under Bun 1.4.4 with the default 16 KiB HTTP-header limit.

A local parser test using the exact Bun 1.4.4 runtime reproduced HTTP 431 with a synthetic 24 KiB header. Bun’s documented `BUN_OPTIONS=--max-http-header-size=65536` accepted that same request; a 72 KiB request still returned 431. The ACAS overlay applies this bound only to the unpublished internal gateway. No upstream code, grant verification, egress ledger, authentication, or sandbox isolation was changed.

After the user recreated the gateway, the exact minimal combined-skill test passed through the running LibreChat agent: `skill(docx)` → `skill(pptx)` → one `bash_tool` call with stdout `ACAS_BOTH_SKILLS_OK`. All three tool calls completed without errors or retries. This establishes the original failure is fixed for the installed bundles.

## Office runner patch preparation — source tests only

At the initial preparation checkpoint, the optional `compose.office.yaml` and source changes were not built/deployed. The latest live section above supersedes that deployment status; the following records the original source-test evidence, not a full document round-trip.

- `.rels` artifact filtering: regression failed before the one-extension fix, then walker/helper suites passed (121 tests). Root and nested relationship parts are collected; the executable-output control remains excluded.
- Full API suite with the upstream CI anonymous-pipe add-on compiled: **533 pass / 2 environment-dependent skips / 0 fail**. A first run without that prerequisite failed 20 tests; pristine upstream failed the same 20. The prerequisite was supplied without changing production code. Skips need tmpfs/Docker/real NsJail.
- API and Node broker bundles build. TypeScript has seven diagnostics, byte-identical on pristine pinned upstream and patched source; not a clean typecheck.
- Optional merged Compose validation: only runner image/build/pull policy differ; other services and existing isolation/auth/manifest/network/mount settings unchanged.
- At preparation, guest pandoc/zip and pinned npm docx were not runtime-verified; they now pass live checks above. The gateway fix brings source deviations to six documented files; API/service lockfiles unchanged.
- LibreOffice is not included: its IPC and the imported helper conflict with the socket/socketpair-blocking sandbox policy. No isolation policy was relaxed.

Build/rollback commands: [README.md](README.md#optional-office-runner-and-gateway-build). Detailed progress: `../HANDOFF.md` and `../docs/superpowers/plans/2026-12-19-office-runtime.md`.

## Remaining work

1. Published DOCX cross-turn continuity now passes; do not generalize it to arbitrary scratch files or process memory.
2. Native `render_document` agent invocation/file delivery now passes for the synthetic DOCX/PPTX fixtures, including same-turn and next-turn sandbox access. Arbitrary-document fidelity and broad live negative variants remain unverified. Sandbox isolation remains intact.
3. Full workspace suites/Lighthouse and remaining negative checks can follow; the whole extension setup is not yet declared complete.


## Native render_document live acceptance (PASS, synthetic fixtures)

The native `render_document` tool was built into `acas-librechat:local`, deployed with `integrations/compose.render-tool.yaml` on internal `render_net`, and verified through the running **ACAS Documents** agent (tools updated to `execute_code` + `render_document`). Live services: chat/codeapi/model HTTP 200; CodeAPI started with `compose.office.yaml`.

- **DOCX:** conversation `41f9e2b7-040d-5b7a-9032-6562f3c102a8`; one tool call on published file_id `cb742c72-5f24-40ad-891d-48857b62b7f1`. Tool returned sandbox path `/mnt/data/rendered-465787d9-162b-4c95-a92f-46ac488dc56a.pdf`; attachment `5f820ebb-be76-41ab-9ed3-a8c17c4f3f97` persisted (14973 bytes, SHA-256 `02703f118f5f96339492a2e2ad444e9984084c847f126b5c632939f4211eaf03`). Authenticated download returned `%PDF-1.7`, 1 A4 page, text `ACAS_OFFICE_ORIGINAL` + Clause/Days/Payment/30; 120-DPI page image inspected clear. Next-turn `bash_tool` in the same conversation saw `/mnt/data/...pdf`, ran `pdftotext`, and generated/downloaded `rendered-page.png` attachment `6991501e-63ab-4800-bd5d-d3ad8e389c49` (8107 bytes), proving next-turn priming.
- **PPTX:** conversation `bc4ea0d9-b9c2-5a3a-a7a7-972e7be8a950`; one tool call on published file_id `45a8942e-6844-4eb2-8c90-dc8020e4728c`. Attachment `86e31adc-1f8d-4d68-b9b9-503a6d312023` (25805 bytes, SHA-256 `4c52bc646ba1f6a9a227b0c76aaaa856116ff6af9daa8ccb0e403b77efc055d9`) downloaded authenticated; 2 pages 720x405 pts; titles `ACAS Integration Test` / `Document Round Trip` and `Synthetic test data` present; both 100-DPI page images inspected with boxes/arrows/oval readable and no visible clipping.
- **Same-turn:** conversation `53c3f47d-771a-5df2-bcc6-97c06d5fb253`; model called `render_document` then `bash_tool` in the same turn, which read `/mnt/data/rendered-98b7bc80-deb7-4a48-867b-011c2746be19.pdf` and printed expected text; attachment `df03758a-b515-45a1-94ac-4ffd5b4a0faa` persisted.
- **Negative live:** missing file_id conversation `dc8a2247-6cc8-5ad7-8306-3fdff3f26eb7` and plain-text file conversation `97f30a98-7903-5ed9-a0f4-810aa17cf5d3` each returned the sanitized unavailable message, no attachment, and no renderer conversion. Cross-tenant/owner, disabled feature, unavailable renderer, oversize, cancellation, publication failure/cleanup are covered by the source test suites, not all re-run live.
- **Evidence:** `/tmp/acas-live-{docx,pptx,docx-nextturn,same-turn,invalid,txt}-events.json`, `/tmp/acas-live-results/` (temporary, mode 0600). Helper tests: packages/api 276 pass / 7 suites; API wiring 262 pass / 5 suites; data-schemas AppService 39 pass; typecheck/builds green.

This is synthetic-fixture integration evidence, not arbitrary-document fidelity or a general security certification.
