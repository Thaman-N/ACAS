# Rendering compatibility test — PASS for synthetic DOCX/PPTX fixtures

## Agreed scope

Test the existing Gotenberg/LibreOffice converter before choosing a permanent agent integration. This is a temporary API/conversion/visual-quality spike, not a new executor or a claim that LibreChat can invoke the renderer. User approved continuing after this distinction was explained.

- Candidate: official Gotenberg **9.16.0 LibreOffice-only** image, MIT project; LibreOffice/dependency notices remain in its distribution.
- Registry-verified pin: `gotenberg/gotenberg@sha256:688e1574bc4506aef9d4b9dafbbbbdee33f5e6e8b8684e212559675f67a38467`.
- Registry linux/amd64 compressed layers: approximately **369 MiB**. Runtime user `gotenberg`; no Chromium module in this variant.
- Upstream references: https://github.com/gotenberg/gotenberg/releases/tag/v9.16.0 and https://gotenberg.dev/docs/libreoffice/convert . Tagged upstream Dockerfile confirms curl is installed for the health check.

## Deployment boundary

`compose.render-smoke.yaml` is standalone: project `acas-render-test`, API on its private **container IP:3000**, its own internal-only network, no host-volume mounts or ACAS network membership, dropped capabilities, no-new-privileges, 1 GiB memory / 128 PID limits. URL downloads and webhooks are disabled. Existing runner seccomp/KVM/auth settings are untouched. Only trusted synthetic test fixtures are in scope for this spike; this is not a completed untrusted-document production security review.

Alternatives considered: install LibreOffice on the host (changes host package state); force LibreOffice into the current runner (conflicts with deliberate socket/socketpair restrictions). Separate existing service is the selected test boundary; permanent integration is not selected.

## Start / stop

From `~/ACAS`:

```bash
sudo docker compose -p acas-render-test -f integrations/compose.render-smoke.yaml up -d --wait --wait-timeout 120
sudo docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' acas-render-test-renderer-1 > /tmp/acas-render-ip.txt
```

After testing, stop only this test stack with:

```bash
sudo docker compose -p acas-render-test -f integrations/compose.render-smoke.yaml down
```

No rebuild/restart of LibreChat or CodeAPI is required. Agent still lacks Docker socket/sudo access; user must start the service.

## Checks and exact stopping point

- [x] Registry tag/digest/platform/config verified; Compose invariants validated locally.
- [x] Host-to-service health: `GET http://<IP from /tmp/acas-render-ip.txt>:3000/health` (disable HTTP proxy inheritance for this private request). Docker's in-container health check already passes.
- [x] Multipart `POST /forms/libreoffice/convert`, field `files`, with downloaded `acas-original.docx` and `acas-edited.docx`; require PDF bytes, not merely HTTP success.
- [x] Inspect PDFs with Poppler: expected page count, marker text, table content; compare original/edited results.
- [x] Render PDF pages to PNG using pdftoppm and visually inspect actual images.
- [x] Recover the exact previously verified PPTX by its recorded SHA-256 and render it: two PDF pages; expected titles/text and native shapes visible.
- [x] Record API, PDF-content and actual image-inspection results below.
- [x] Decided and implemented the native `render_document` integration; live DOCX/PPTX agent calls, authenticated PDF download and sandbox continuity pass in `SMOKE-RESULTS.md`.

Current status: user logs confirm healthy Gotenberg 9.16.0 / LibreOffice 26.8.3.1. Original loopback port declaration was ineffective: Docker does not publish ports for an internal-only container (Moby discussion #53256). Removed that misleading declaration, not the internal network. User saved its IP; native Linux host access now works with `requests.Session.trust_env=False`, so private files do not go through environment-configured HTTP proxies. Three conversions and four actual page-image inspections passed. No restart/rebuild is needed. OpenTelemetry missing-host-id warnings are not startup failure.

This direct-IP approach is for this native Linux smoke test, not Docker Desktop or a permanent stable endpoint. Rediscover the IP after container recreation. Reference: https://github.com/moby/moby/discussions/53256 .

## Actual rendering evidence

All three multipart requests returned HTTP 200, `application/pdf`, and verified `%PDF-` bytes. Poppler confirms LibreOffice 26.8.3.1 produced the PDFs. Output under `/tmp/acas-document-results/rendered/`:

| PDF | Bytes | Pages | SHA-256 |
| --- | --- | --- | --- |
| `acas-original.pdf` | 14973 | 1, A4 | `d6875e45c5955336818ab3f2cafb6902ede1108669204a0a767c54b1b30d67b8` |
| `acas-edited.pdf` | 14708 | 1, A4 | `8fea19b07e85a41b4323c30c3fb49d5005a3f2b2433269d92e762810c821d403` |
| `overview.pdf` | 25805 | 2, 16:9 | `b7224c15fa7100ab6477130f72d0eb64de0c6bad724d75f23560a94b4c8875cc` |

DOCX text assertions: each correct original/edited marker present, opposite marker absent; Clause/Days/Payment/30 table text present; exactly one page each. Both actual 120-DPI page images inspected: readable marker, aligned table borders/cells, no visible clipping/overlap.

PPTX fixture recovered from existing authenticated conversation `69c5d7f0-fb52-5235-a90b-a5ef871025f2`, not regenerated. Used only the final 16406-byte file matching SHA-256 `b5d969dc9aacb7ed6d9b6226a6fec185cbb552a416fd7b7eb250746a11216c12`; ignored an earlier different snapshot. Both PDF pages preserve titles `ACAS Integration Test` / `Document Round Trip` and `Synthetic test data`. Actual slide images inspected: Input → Process → Output rounded boxes/arrows and centered Round Trip oval visible, text readable, no clipping/overlap.

Artifacts: PDFs, extracted `.txt`, DOCX page PNGs, `overview-{1,2}.png`, and `verification.json` in that output directory. PDF binary hashes are snapshots, not cross-run determinism guarantees (creation timestamps vary). This is small-sample visual QA, not Microsoft Office pixel parity, arbitrary document fidelity, accessibility certification, or agent integration.

## Cross-turn check already passed

Same ACAS Documents conversation `17d4fe93-2041-417c-95e2-cbe2d7fc4571`, a new user turn after the successful edit, without explicitly reattaching files or repairing them: both published DOCX paths were automatically mounted with byte-identical hashes. The edited file's ZIP CRC and expected edited text passed. Actual stdout: `ACAS_AUTOMATIC_CROSS_TURN_PASS`.

Evidence: mode-0600 `/tmp/acas-office-cross-turn-{run,events,messages}.json`. This proves carryover of these two **published DOCX files**, not every arbitrary unpacked scratch file or Python process state. The earlier unpublished-manifest probe is not evidence against published-file continuity.
