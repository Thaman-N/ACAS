# Reused skills and execution service

## Status

**Latest checkpoint (2026-12-21): count-overflow publication fix deployed and coordinator-accepted.** [Rollout report](../docs/superpowers/reviews/2026-12-21-output-handoff-rollout.md) records the reviewed one-condition patch, preserved bounds/inspection,412 targeted tests, corrected candidate/live probe with old-image counterexample, and protected data/config preservation. Current app image is `sha256:f3572f12588666cdfeb9475bd4e12cf75fdba28e908b2f7e44a34fb42455961b`; the previous audited image is retained under the report's rollback tag. Current agent uses OpenRouter/Nemotron, not the historical Qwen configuration below. A/B/C are closed; no new model demo or packaging-only rebuild is needed. General Word acceptance and model version choice remain limited; no new legal-accuracy claim.

**Previous checkpoint (2026-12-20): renderer fixes deployed and live-tested.** [RENDER-REVIEW.md](RENDER-REVIEW.md) records the three fixes, fully green owning API/Express suites, clean typecheck/lint, Lighthouse and fresh normal-user Qwen DOCX/PPTX/same-/next-turn acceptance plus real cross-user denial. Retained-file cleanup is now enabled after current and both supported rollback readers passed compatibility checks; the remaining disposable fixture was erased with the existing guarded operator tool. Different rollback versions require a fresh reader audit; shared sandbox snapshots follow normal retention. The later [NDA workflow baseline](../evals/nda/RESULTS.md) found separate final-version/publication and acceptance-helper gaps despite correct small-fixture policy decisions/PDF text; the specific configured-count publication cause is now fixed as above, not every final-version/acceptance problem. Old local images may contain private env/uploads; keep them private. Docker works directly; old standalone smoke renderer remains stopped.

- Installed Anthropic DOCX and PPTX skills in the running LibreChat account through the native skill-import API. Full resources and per-skill licenses are preserved under `skills/`.
- Created **ACAS Documents**, a LibreChat agent using local Qwen, with skills enabled and Run Code selected.
- Verified a real agent round-trip: Qwen called `skill(pptx)`, then `read_file(skills/pptx/scripts/slide_text.py)`, and identified the function in that resource.
- Upstream executor is running after the bridge correction. Real agent-driven code execution and authenticated generated-file download passed.
- Earlier DOCX/revision and PPTX samples were generated and independently downloaded/checked. The original Word revision sample needed package repair.
- **Latest:** rebuilt runner/gateway now pass a clean two-execution DOCX creation/unpack/edit/repack test without repair. Independently downloaded original/edited packages preserve all 17 parts, including 5 `.rels`; only document.xml changes and the table remains intact.
- Combined-skill execution now passes after the bounded gateway header-size fix: both skills load and a single sandbox command succeeds without retry. Gotenberg/LibreOffice also passes DOCX/PPTX conversion and visual checks; the native agent tool is now deployed, with earlier live acceptance below and independent review findings linked above.
- Full evidence, sample hashes, test conversations, and remaining issues: [SMOKE-RESULTS.md](SMOKE-RESULTS.md). This is not a claim that extension setup is complete.

## Upstream versions

| Component | Source revision | License |
| --- | --- | --- |
| `skills/docx`, `skills/pptx` | [anthropics/skills](https://github.com/anthropics/skills), `c82f95bc9d46711013adb11f692bcd915f559ce0` | Apache-2.0, individual `LICENSE.txt` retained |
| `code-interpreter/` | [LibreChat-AI/code-interpreter](https://github.com/LibreChat-AI/code-interpreter), `fb8005533a764ac515666fd147b83ce04b103107` | Apache-2.0, `LICENSE` and `NOTICE` retained |

These directories started as pinned upstream snapshots. Local runner changes are prepared: `.rels` output support with a regression test; npm `docx@9.18.0` in the offline package manifest; guest `pandoc` and `zip` in `api/Dockerfile`. The live runner rebuild verified those dependencies, but also exposed a second `.rels` filter in `packages/code/src/protocol.ts`. Its one-extension fix and regression test are now deployed in the local gateway and the live two-execution round-trip passes. All six modified upstream files carry ACAS modification notices. See the active [office-runtime plan](../docs/superpowers/plans/2026-12-19-office-runtime.md) and `../HANDOFF.md` before building. `compose.codeapi.yaml` still selects the original immutable image digests for all six upstream application/runner images. Redis retains its upstream image reference. MinIO uses the digest-pinned Chainguard MinIO image documented below.

The interpreter revision is pinned to a commit with all published prebuilt images. The inspected v1.9.1 release commit did not have corresponding published `sha-<commit>` images; its configuration was not mixed with newer images.

## MinIO registry fix

The initial startup failed because `quay.io/minio/minio:latest` returns 401 even after obtaining an anonymous registry token. Docker Hub’s `minio/minio` also refused anonymous access. This matches [upstream issue #468](https://github.com/LibreChat-AI/code-interpreter/issues/468), not a requirement to add personal registry credentials.

The overlay now uses `cgr.dev/chainguard/minio@sha256:a9e0dbb756a51d4fdbf529f1b8918ef497578517cb964d9a1c57ab7978dacd4a`, from [Chainguard’s documented MinIO package](https://github.com/chainguard-images/images/tree/main/images/minio). Verified anonymous-token manifest access, immutable-reference HEAD, linux/amd64 availability, `/usr/bin/minio` entrypoint, and the image’s writable `/data` directory for its non-root UID 65532. The existing command, credentials, private networking, and data volume are retained.

This changes the image distributor, not the S3 server implementation. User-provided runtime logs now confirm the replacement image started, and the file server created its bucket successfully. File upload/download round-trips remain to verify. Do not delete volumes or run `docker login` as a workaround.

## Start the original pinned interpreter (baseline only)

For the currently deployed native-renderer + Office setup, use [SETUP.md's restore commands](../SETUP.md#restore-this-machines-existing-document-stack); omitting its overlays reverts those features. The commands below document the original stock baseline, not the current restore procedure.

From the ACAS repository root:

```bash
sudo docker compose \
  --env-file integrations/code-interpreter/.env \
  -p acas-code \
  -f integrations/code-interpreter/docker-compose.yaml \
  -f integrations/compose.codeapi.yaml up -d

sudo docker compose -f docker-compose.yml -f compose.acas.yaml up -d --force-recreate api
```

The first command starts eight upstream services: API, worker, file server, egress gateway, tool-call server, sandbox runner, Redis, and MinIO. The runner download is approximately 1.3 GiB compressed; other images share some layers. No local source build is needed.

- `/dev/kvm` must exist; the prepared stack retains KVM sandboxing and hardening defaults.
- Only the interpreter API is published, at `127.0.0.1:3112`.
- Redis, MinIO, runner, file-server, and gateway ports are not published.
- Only the interpreter API joins LibreChat’s existing `acas_default` network, under alias `acas-codeapi`.
- LibreChat uses `http://acas-codeapi:3112/v1`, not a hosted executor.
- Local mode is disabled. The upstream setup helper generated matching JWT authentication and execution-manifest keys.
- Credentials are in ignored mode-0600 `.env` files. Do not publish them or rotate the application’s original credential-encryption keys.
- Worker/runner concurrency is reduced to two for the local machine.
- Remote-machine bridge enrollment is explicitly disabled (static bridge mode, no bridge token, no dynamic workers). This stack uses the HTTP sandbox backend, not a remote worker. User JWT authentication, KVM, signed execution manifests, and hardened sandbox mode remain enabled.

Inspect status/logs using the same Compose flags:

```bash
sudo docker compose --env-file integrations/code-interpreter/.env -p acas-code \
  -f integrations/code-interpreter/docker-compose.yaml -f integrations/compose.codeapi.yaml ps
sudo docker compose --env-file integrations/code-interpreter/.env -p acas-code \
  -f integrations/code-interpreter/docker-compose.yaml -f integrations/compose.codeapi.yaml logs --tail=100 api service-worker sandbox-runner
```

Stop with the same flags and `down`; do not add `-v` unless you intend to delete stored interpreter data.

## API bridge startup correction

The first complete startup log showed `CODEAPI_BRIDGE_WORKER_ID is required in CODEAPI_HARDENED_SANDBOX_MODE`. Our initial environment enabled paired remote-machine enrollment without a worker, although this setup only needs the local HTTP sandbox. The override now disables the unused bridge on API/worker instead of supplying a fake worker or disabling hardening.

Reproduced the exact error with upstream `validateApiBridgePolicy()` and the resolved Compose environment, then verified API/worker security/startup validators pass after the change. Apply it without replacing stored data:

```bash
sudo docker compose --env-file integrations/code-interpreter/.env -p acas-code \
  -f integrations/code-interpreter/docker-compose.yaml -f integrations/compose.codeapi.yaml up -d api service-worker
```

## Combined-skills header-size correction

Runner logs traced the combined DOCX+PPTX failure to HTTP 431 when a file-list grant header exceeded the internal Bun gateway’s default 16 KiB parser limit. `compose.codeapi.yaml` sets `BUN_OPTIONS=--max-http-header-size=65536` on **egress_gateway only**. That documented Bun option was tested against exact runtime version 1.4.4: a 24 KiB test header changes from 431 to 200, while a 72 KiB header remains rejected. Authentication, grant checks, the egress ledger, and isolation remain enabled.

Apply the setting without restarting other services:

```bash
sudo docker compose --env-file integrations/code-interpreter/.env -p acas-code \
  -f integrations/code-interpreter/docker-compose.yaml -f integrations/compose.codeapi.yaml up -d --no-deps egress_gateway
```

The end-to-end combined-skill retest passed after recreation (conversation `53ed88bd-f25e-5ec3-be15-cebcebe1de85`): both skills loaded and exactly one sandbox echo succeeded without retries. This is a bounded setting for the current bundles, not an unlimited header allowance.

## Reproduce configuration on another checkout

1. Start the baseline LibreChat stack so its `acas_default` network exists.
2. Copy `codeapi.env.example` to `code-interpreter/.env` and generate a different `openssl rand -hex 32` value for each blank secret. Set both application/interpreter `.env` permissions to `0600`.
3. From the ACAS root, run the existing upstream helper:

```bash
node integrations/code-interpreter/scripts/setup-local-auth-env.js \
  --librechat "$PWD" \
  --codeapi-env "$PWD/integrations/code-interpreter/.env" \
  --base-url http://acas-codeapi:3112/v1
chmod 600 .env integrations/code-interpreter/.env
```

4. Start the services using the commands above.
5. Import the skills into the intended LibreChat account. Zip the entire `skills/docx/` or `skills/pptx/` directory including resources and license, then upload it through the Skills import UI. The setup session used the same native `/api/skills/import` endpoint; no custom skill loader exists.
6. Create/select an agent using the intended model, enable those skills, and add Run Code. Imports are persisted in LibreChat’s database; the checked-in snapshots are not a second startup-loaded catalog.

## Optional Office runner and gateway build

`compose.office.yaml` changes only the runner and egress gateway image/build selections. It uses the upstream `api/Dockerfile` target `sandbox-runner-true`, retaining KVM, NsJail, existing signed-execution settings, mounts, private networking, and output limits. The other six service definitions are unchanged. The gateway uses its upstream production Dockerfile and retains the bounded 64 KiB header setting, egress ledger, grants, budgets, and path validation. Added apt packages are inside the Debian **guest**, not only the Fedora launcher.

From `~/ACAS`, in Bash:

```bash
acas_office() {
  sudo docker compose --env-file integrations/code-interpreter/.env -p acas-code \
    -f integrations/code-interpreter/docker-compose.yaml \
    -f integrations/compose.codeapi.yaml -f integrations/compose.office.yaml "$@"
}

acas_office build sandbox-runner egress_gateway &&
  acas_office up -d --no-deps --no-build --wait --wait-timeout 360 sandbox-runner egress_gateway
```

This first source build compiles the upstream runner and its offline language packages; it is substantially heavier than pulling the prebuilt image. It does not stop the existing runner while building. `&&` prevents replacement after a failed build. Avoid concurrent document execution when replacing the runner. Do not prune images or delete volumes.

**Current checkpoint: both Office images are deployed and the clean document round-trip passes. No further rebuild is requested.** For future gateway-only source changes, use:

```bash
acas_office build egress_gateway &&
  acas_office up -d --no-deps --no-build --wait --wait-timeout 120 egress_gateway
```

**After successful deployment, include `compose.office.yaml` on future interpreter bring-ups.** Omitting it selects the stock runner again. To deliberately roll back only the runner:

```bash
sudo docker compose --env-file integrations/code-interpreter/.env -p acas-code \
  -f integrations/code-interpreter/docker-compose.yaml -f integrations/compose.codeapi.yaml \
  up -d --no-deps --no-build --wait --wait-timeout 360 sandbox-runner
```

Preparation checks: merged Compose comparison passed; only runner/gateway image/build/pull policy differ. API suite: 533 pass, 2 environment-dependent skips, 0 failures after compiling the existing anonymous-pipe add-on as upstream CI does. API/broker bundles build. The seven TypeScript diagnostics are byte-identical on pristine upstream and patched source; no unrelated type fixes made. Protocol regression suite: 33 pass; gateway: 35 pass; full service suite: 1432 pass / 72 skip / 0 fail. Live npm DOCX generation and pandoc/zip checks passed. After gateway deployment, all 17 Word parts (5 `.rels`) survived a separate execution, and the edited output passed independent ZIP/XML/relationship-target/table checks. No repair/re-extraction was needed; automatic published-DOCX cross-turn carryover also passes. Separate synthetic rendering results are in [RENDERING-SMOKE.md](RENDERING-SMOKE.md); arbitrary-document fidelity is not established.

LibreOffice is intentionally **not** installed by this overlay. The current seccomp policy blocks both `socket()` and `socketpair()`; the imported soffice compatibility helper is not a demonstrated solution under that policy. Rendering requires a separately evaluated existing integration, not relaxed sandbox isolation.

## Optional native document-rendering deployment

The model-facing `render_document` tool is implemented, built into the local `acas-librechat:local` image, and deployed with the renderer overlay. Live Qwen DOCX/PPTX rendering, authenticated PDF download, history persistence, same-turn and next-turn CodeAPI file access passed. The standalone smoke stack is unchanged.

`integrations/compose.render-tool.yaml` adds a pinned, unpublished, non-root Gotenberg 9.16.0 renderer on an internal `render_net` network and attaches only the API service to that network plus the existing default network. The renderer retains the smoke settings: `cap_drop: ALL`, `no-new-privileges`, no download-from/webhook, 1 GiB memory and 128 PID limits. No CodeAPI service, sandbox, KVM, auth, or storage setting changes. `librechat.acas.yaml` enables `documentRendering` with the stable DNS origin `http://renderer:3000` (60s timeout, 20 MiB byte limit).

After the source checks pass, build and deploy with user-run sudo (a failed build leaves the existing pinned API image untouched):

```bash
cd ~/ACAS
sudo docker build -t acas-librechat:local .
sudo docker compose -f docker-compose.yml -f compose.acas.yaml \
  -f integrations/compose.render-tool.yaml up -d --no-build --force-recreate renderer api
```

When starting or recreating the interpreter, keep including `compose.office.yaml` in the `acas-code` command shown above; do not use `down -v`, rotate keys, or prune working images. Roll back the application to the pinned prebuilt API by recreating `api` with only the baseline files, then stop the renderer overlay:

```bash
sudo docker compose -f docker-compose.yml -f compose.acas.yaml \
  up -d --no-deps --force-recreate api
sudo docker compose -f docker-compose.yml -f compose.acas.yaml \
  -f integrations/compose.render-tool.yaml stop renderer
```

Merged Compose validation passed without printing `.env` secrets: the overlay changes only `api` image/network membership and adds the isolated `renderer` service/`render_net`; the pinned baseline API digest and all other services are unchanged. The YAML config validates with `documentRendering` enabled. Runtime build, agent invocation, attachment download and cross-turn verification passed; the optional standalone smoke container `acas-render-test-renderer-1` is now stopped. The three independent review findings are now fixed and re-tested; the separately approved retained-file cleanup rollout is also complete; see [RENDER-REVIEW.md](RENDER-REVIEW.md) for reader compatibility and retention limits.

## Dependency checks still required

The selected skill files are unmodified and describe their original runtime. Installing their instructions does not install all executables they mention. Actual checks and results are recorded in [SMOKE-RESULTS.md](SMOKE-RESULTS.md).

- Actual sandbox checks confirm `python-docx`, `python-pptx`, lxml, defusedxml, Pillow, npm `pptxgenjs`, and pdftoppm are present.
- Live rebuilt guest confirms npm `docx` creates a valid ZIP package, pandoc 3.1.11.1 runs, and zip 3.0 runs.
- LibreOffice remains intentionally absent from the code sandbox. Separate Gotenberg/LibreOffice conversion and visual inspection pass for synthetic DOCX/PPTX samples; the native `render_document` tool is deployed, while the imported skills' local soffice scripts still cannot run LibreOffice inside the sandbox. Poppler is present.
- Simple downloads and an earlier repaired tracked-change DOCX passed independent checks. The latest deployed runner/gateway pass a small unpacked two-execution Word edit without repair; `.rels` persisted. Automatic cross-turn carryover of published DOCX outputs is verified; arbitrary scratch/process-state continuity and general document fidelity remain unverified.
- Existing `docx-mcp` was researched as another Word-editing option, not installed. It should be compared if the skill/runtime combination is a poor fit; do not build a replacement OOXML engine.

## Next verification

1. Automatic published-DOCX cross-turn carryover now passes with exact original/edited hashes. Arbitrary raw scratch-file/process state continuity is not established.
2. Native agent integration, the three review fixes and fresh Qwen positive/negative acceptance are complete. Next audit deployed/rollback reader compatibility before enabling retained-file cleanup; see [RENDER-REVIEW.md](RENDER-REVIEW.md). Do not force-delete retained data, repeat converter research, publish older secret-bearing local images or relax runner isolation.
3. Keep [SMOKE-RESULTS.md](SMOKE-RESULTS.md) and `../HANDOFF.md` current before continuing other parsing/research setup. No custom RAG is implemented.
