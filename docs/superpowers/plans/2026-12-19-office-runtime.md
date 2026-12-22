# Office Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Preserve unpacked Office relationship files and provide the existing document skills’ non-rendering dependencies.

**Architecture:** Patch the existing upstream runner and its independent gateway artifact policy, not a new executor. Use upstream Dockerfiles, retaining KVM and existing security checks. Both runner and gateway are now deployed; the small two-execution Word round-trip passes independent download/ZIP/XML checks.

**Tech Stack:** Existing Bun runner/tests, npm docx, Debian pandoc/zip, Docker Compose.

**Spec:** `HANDOFF.md`, remaining editing/runtime dependencies; user authorized continuing this setup inline.

## Global Constraints

- Retain KVM, NsJail, authentication, signed execution, and existing output limits.
- No additional harness, custom document engine, or RAG implementation.
- Do not commit, push, change runtime volumes, or claim unrun runtime checks.
- Rendering remains separate: the current policy blocks both socket and socketpair; do not relax it to make LibreOffice work.

## Review Focus

- Root `_rels/.rels` and nested relationship parts must be retained.
- Unsupported executable output must remain filtered.
- Existing path, size, and output-count restrictions must remain intact.
- Packages must enter the guest, not only the outer container.
- A failed build must not replace the working runner.

### Task 1: Relationship-file regression

Files: `integrations/code-interpreter/api/src/walker.test.ts`, `api/src/job.ts`.

- [x] Add a real-filesystem walker test for root/nested `.rels` plus an unsupported `.exe` control.
- [x] Run it and observe failure; add only `.rels` to the existing output set.
- [x] Run walker tests: 70 pass, 0 fail, 199 assertions.
- [x] Run `src/job-helpers.test.ts` with walker: 121 pass / 0 fail. TypeScript comparison against pristine pinned revision gives byte-identical seven errors; API lockfile unchanged.
- [x] Run full API suite with upstream CI's compiled anonymous-pipe add-on: 533 pass / 2 environment-dependent skips / 0 fail. API and broker bundles build.

### Task 2: Rebuild inputs

Files: upstream `api/Dockerfile`, `javascript-packages.txt`; new `integrations/compose.office.yaml`.

- [x] Add pinned npm `docx@9.18.0` to `javascript-packages.txt` (npm metadata: MIT, Node >=16).
- [x] Add guest pandoc and zip to the `sandbox-build` apt package list in `api/Dockerfile`.
- [x] Supply optional `integrations/compose.office.yaml`, source-building only `sandbox-runner-true` with a local image name. Other service/device/security settings unchanged.
- [x] Validate merged Compose, build inputs, and provenance. Pristine comparison identifies exactly four modified upstream files; each carries a modification notice. Build/rollback instructions in `integrations/README.md`. No LibreOffice or policy relaxation.

**Checkpoint:** Tasks 1–3 and gateway follow-up complete for the small non-rendering smoke workflow. User deployed both images. Conversation `17d4fe93-2041-417c-95e2-cbe2d7fc4571`: two distinct bash executions, all 17 file parts / 5 `.rels` preserved before edit, no retries/repair. Independent downloaded-byte checks pass; see SMOKE-RESULTS for hashes. No more rebuild is requested.

**Preparation review:** Self-review (no subagent tool): inspected all four upstream diffs and merged Compose invariants. Final API rerun after modification notices: 533 pass / 2 skip / 0 fail. No unrelated fixes or security-policy changes. Runtime round-trip and automatic cross-turn carryover of the published DOCX files now pass; arbitrary scratch-file continuity and arbitrary-document fidelity remain unverified; the separate small-sample rendering spike now passes. No commits/pushes. Gateway follow-up self-review: exactly two additional modified upstream files; service lockfile unchanged; only the requested extension and deployment inputs change.

### Task 3: Deployment and round-trip

- [x] User built/recreated the runner. Real execution confirms npm docx generation, pandoc 3.1.11.1 and zip 3.0.
- [x] User built/recreated only `egress_gateway` for the additional policy fix; runner was not rebuilt again.
- [x] Verify actual `.rels` persistence across calls, npm DOCX creation, pandoc/zip availability, and a Word archive round-trip without manual repair.
- [x] Independently download both DOCX files: CRC/XML/relationship targets valid, same member set, all non-document parts byte-identical, requested paragraph edit and table correct.
- [x] Update HANDOFF/SMOKE-RESULTS with actual results; rendering explicitly remains a separate, unverified integration.

### Live-test finding: second artifact extension policy

**Ruling:** Include the existing gateway in this patch — live generation reported 5/19 failed uploads and the independent gateway protocol allowlist rejects `.rels`. Runner-only deployment cannot fix this; cost is one additional small service build, not a repeat runtime build. Existing auth, path validation, output budgets, ledger, and sandbox policies stay unchanged.

- [x] Locate all callers of `isSupportedBridgeArtifactName`: gateway and native-programmatic artifact filtering.
- [x] Add a regression for root/nested `.rels` and rejected `.exe`; observe RED, then add only `.rels` to `BRIDGE_ARTIFACT_EXTENSIONS` in `packages/code/src/protocol.ts` (with modification notices).
- [x] Protocol suite: 33 pass. Gateway suite: 35 pass. Full service suite: 1432 pass / 72 environment-dependent skip / 0 fail, 5163 assertions. Gateway bundles successfully.
- [x] Extend `compose.office.yaml` with upstream production gateway build; merged config preserves everything except runner/gateway image/build/pull policy.
- [x] Deploy gateway and rerun creation/unpack/verify/edit as distinct tool calls **within one agent turn**, then independently download/check original and edited packages. A separate-turn probe lacked its manifest; this remains inconclusive and must not justify unrelated app changes.

**Final review:** Self-review (no subagent tool). Verified both actual tool calls completed with no delivery warnings, retries, re-extraction or repairs; independently checked downloaded bytes. No code changes during runtime verification. Remaining untested boundaries are recorded explicitly rather than claimed complete.

### Approved follow-up verification

- [x] Automatic published-file cross-turn check: same conversation, new user turn, no explicit reattachment; both DOCX files mount at known paths with exact original hashes. Edited ZIP/text assertion passes. Evidence `/tmp/acas-office-cross-turn-{run,events,messages}.json`.
- [x] User approved a temporary rendering API/conversion/visual-quality spike using an existing renderer, separate from permanent agent integration. Design, trade-offs and test steps: `integrations/RENDERING-SMOKE.md`.
- [x] Prepare digest-pinned Gotenberg 9.16.0 LibreOffice-only standalone Compose. Validate internal-only network, no published ports or host mounts/capabilities, resource limits, URL-download/webhook disable flags. Host uses private container IP:3000; Docker does not publish ports for internal-only containers. Official tagged Dockerfile confirms health-check executable.
- [x] User started renderer; host health HTTP 200. Both DOCX conversions and exact existing PPTX return verified PDF bytes. Pages/text assertions pass (1+1+2 pages); all four 120-DPI page images actually inspected, readable with expected table/shapes and no visible overlap/clipping. Evidence `integrations/RENDERING-SMOKE.md`, outputs `/tmp/acas-document-results/rendered/`.
- [ ] Decide permanent agent integration after successful spike results. The converter is verified for these fixtures; agent-to-renderer invocation/file delivery is not implemented or tested.

**Test prerequisite:** Host had no redis-server. Downloaded distro redis-server/redis-tools/liblzf1 packages and extracted only under `/tmp/acas-office-redis` (no system installs or production Redis changes). Use scratch bin in PATH and scratch library directory in LD_LIBRARY_PATH for service tests. Original 9 gateway failures were missing-Redis ENOENT; after supplying it all 35 pass.
