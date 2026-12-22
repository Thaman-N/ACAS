# Output Handoff Rollout Plan — Assignment C

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Execute inline, track the checks below, and return one precise report. The coordinator reviews results; the human only relays task/report paths.

**Authorization:** user approved this bounded workhorse rollout on2026-12-21. This supersedes the earlier “deployment not authorized” status **only for Assignment C**. No further routine approval is needed inside this scope; failure rollback is pre-authorized. The user reports containers are down and explicitly authorizes restoring the existing stacks first using Task0 below.

**Goal:** put the reviewed output-publication fix into the running application without changing accounts, stored documents, configuration or other services.

**Architecture:** build a private candidate with the existing Dockerfile, audit/probe it before promotion, preserve the current image, then recreate only `api` through the existing three-file Compose stack. Verify the running image and its actual compiled preflight function, not merely host source or HTTP200.

**Tech Stack:** existing Docker/Compose, Node built-in `assert`/filesystem/hash APIs, deployed `@librechat/api`. No new dependencies or permanent deployment framework.

**Spec:** [coordinator acceptance](../reviews/2026-12-21-output-handoff-implementation.md#coordinator-review--2026-12-21). Source reviewed SHA256: `552a09e0c96f3d336d2349c8fc9a6a248511445e43a5c6bcdbaf2869e2b2680c` for `packages/api/src/files/code/preflight.ts`.

## Scope and safety

- No business-code, Dockerfile/base-version, dependency/lock, YAML, database-schema, agent/skill, auth, key or sandbox/network-policy changes. No commits/pushes, volume deletion, image/cache prune, public image publishing or rerunning Assignments A/B.
- **One allowed hygiene edit:** `.dockerignore` currently excludes runtime uploads/images/logs/skill/integrations/env/test sessions, but not evaluation artifacts. Add `evals/**/artifacts` so ignored local evaluation/user outputs are not baked into the image. Do not delete/move the outputs or weaken existing exclusions. If another suspected sensitive path requires an unplanned edit, stop before promotion and report it without its contents.
- Use existing Docker permissions directly; `sg docker -c '…'` only if this shell has stale group membership. No system/package/group changes.
- Private logs/scripts/projections: `/home/thaman/.cache/acas-output-handoff-rollout/`, dirs0700/files0600, not `/tmp`. Never dump full `docker inspect`, expanded Compose, env, keys, raw sessions, user text or scoped handles into tool output/public reports. Inspect only required non-secret fields.
- Keep the real user/account/agent/thread/files. Read-only verification is allowed; no account creation/deletion, login/session fabrication, key retrieval, live inference or legal benchmark. Do not start Qwen or touch the stopped standalone smoke renderer.
- Use the existing recipe/cache, no `--pull=true` or `--no-cache`, no version upgrades. Record runtime/OS package inventories versus the old image; unexpected dependency/version changes block promotion. Dockerfile's existing locked `npm ci` **inside the image** is allowed; no host repository dependency install.

## Review focus

1. Wrong/stale code: source fingerprint plus actual compiled-function probe, both candidate and deployed.
2. Image contains private runtime/evaluation data: bare-image audit before promotion, no mounts/runtime env/network.
3. Unrelated services recreated: record container/image IDs before/after; only API may change.
4. Data/config/model settings changed: scoped read-only pre/post checks, identical persistent mounts/configuration, no write-side “repair”.
5. Failed startup/probe: preserved running-image rollback tag, bounded health deadline, automatic API-only rollback.

## Task0 — start the existing containers first

The user says the containers are down. Restore them as part of this job; do not report BLOCKED merely because they are stopped. From `/home/thaman/ACAS`, use the existing local images, configuration and volumes:

```bash
docker compose --env-file integrations/code-interpreter/.env -p acas-code \
  -f integrations/code-interpreter/docker-compose.yaml \
  -f integrations/compose.codeapi.yaml -f integrations/compose.office.yaml \
  up -d --no-recreate --no-build --pull never

docker compose -f docker-compose.yml -f compose.acas.yaml \
  -f integrations/compose.render-tool.yaml \
  up -d --no-recreate --no-build --pull never
```

- [x] Run these commands, allow normal startup, and record service/health results. They start existing stopped containers without recreating them; missing containers may be created only from existing local images/configuration/volumes. No pulls, builds, `down`, deletion or configuration edits during startup.
- [x] Do not start Qwen or the old standalone render-smoke stack. Both Office and render-tool overlays above are required.
- [x] Take Task1's preservation baseline **after** restoration. Starting the stacks is authorized; after that baseline, only the planned API recreation is allowed. Distinguish startup actions from rollout actions in the report.
- [x] If Docker is inaccessible, an image is missing, or a service genuinely fails startup, report the exact service/error safely. Do not treat stopped state itself as a new design problem or request another approval.

## Task1 — preflight, build and audit without changing the running app

**Files:** optional stated `.dockerignore` edit; private probe/audit scripts/evidence only. Existing Compose files are inputs, not edit targets.

- [x] **Capture baseline and prove the right patch.** Verify the source SHA above. Record the actual running API container/image ID and `acas-librechat:local` image ID; require these match. Expected previously audited current image is `sha256:8af09d894b671d1b8b6e7a4bb2977ea82f3c94b44af8628c221599778f6d9e74`; if different, stop and report drift, not an assumed rollback. Record non-API container/image IDs, API mount sources/targets, and baseline health statuses. Validate the full Compose stack with `config -q` (never print expanded configuration).
- [x] **Capture narrow data invariants.** Use existing local read-only Mongo/filesystem access to record protected owner/thread existence, ACAS Documents provider/model/tools/model_parameters, relevant File metadata and primary-file hashes; no password/key/session/text projections. Protected IDs are already in the existing handoff/private evidence—do not guess by display name. Record the non-secret `librechat.acas.yaml` hash and secret-file permission metadata, not secret-file contents. Preserve Nemotron, tools, maxContextTokens262144 and max_tokens4096. No generic backup/collector or raw DB dump. Explain concurrent/retention changes rather than altering data to force equality.
- [x] **Preserve rollback first.** Use UTC `STAMP=$(date -u +%Y%m%dT%H%M%SZ)`, `ROLLBACK=acas-librechat:before-output-handoff-$STAMP`, `CANDIDATE=acas-librechat:output-handoff-$STAMP`. Tag the actual running image as `$ROLLBACK` and save the exact names/IDs privately. Do not select older `before-render-fixes` images; some contain secrets.
- [x] **Apply the single ignore rule and build the candidate** from `/home/thaman/ACAS`, leaving `acas-librechat:local` and the live API untouched:
  ```bash
  docker build --pull=false -t "$CANDIDATE" .
  ```
  Save build output privately. Do not broaden source/dependency changes to fix build errors. Compare candidate runtime/OS dependency versions with the old image before promotion; retain evidence.
- [x] **Audit the candidate without mounts, runtime env or network.** Use a disposable `docker run --rm --network none --entrypoint node "$CANDIDATE" …` process, never boot the server. Assert `/app/.env` is the intentional empty placeholder; private integration/env/test-session paths absent; `/app/uploads` and `/app/skill` empty; no evaluation `artifacts` tree. Preserve packaged public UI images—do not confuse them with host runtime uploads. Check only known source/runtime paths, excluding dependency-shipped public test fixtures from blanket env-name assertions. Print booleans/counts only. This is a known-path audit, not a claim of forensic erasure of older caches.
- [x] **Create one short private stdin probe using `node:assert/strict`.** Require the actual `/app/packages/api/dist/index.cjs` export and assert the image's source SHA matches the reviewed file. Use only synthetic in-memory artifact descriptors/4-byte buffers; no DB/network/tool execution. Assert and summarize these cases:
  | Case | Required result |
  | --- | --- |
  | inspection off, artifact3/configured limit2, enough bytes | exactly2 prepares, 2 prepared entries, no fallbacks, overflow not returned/prepared |
  | inspection off, artifact12/configured limit12 | 0 prepares, 12 fallbacks (hard-count behavior unchanged) |
  | active content PII pattern, artifact3/configured limit2 | rejects with `content_filter_uninspectable`, 0 prepares |
  | inspection off, artifact3/configured limit2, per-file4/aggregate4 bytes | 1 prepare, first entry prepared, second fallback; no extra download |
  Run it via stdin in another bare candidate container (`docker run --rm -i --network none --entrypoint node "$CANDIDATE" - < probe.js`). Exit nonzero on any failed assertion; sanitize errors. Retain the same script for the live-image check. No new test framework or repository script needed.

**Task1 gate:** all checks pass before changing the local tag or recreating API. Otherwise leave the app untouched and report BLOCKED; don't promote on a partial pass.

## Task2 — API-only rollout, verification, rollback if needed

**Files:** update `NEXT.md`, `HANDOFF.md`, and relevant current integration status; create `docs/superpowers/reviews/2026-12-21-output-handoff-rollout.md`. Do not rewrite historical Qwen/Nemotron results.

- [x] **Promote and recreate only API.** One brief API interruption is authorized. Check existing activity indicators first; if chat/upload/publication work is visibly active, wait up to180s rather than interrupting it, then report BLOCKED if still active. Do not treat an empty map imported in a separate Node process as evidence that the running server is idle. From repository root, with the verified candidate/rollback variables restored from private evidence if this is a fresh shell:
  ```bash
  docker tag "$CANDIDATE" acas-librechat:local
  docker compose -f docker-compose.yml -f compose.acas.yaml \
    -f integrations/compose.render-tool.yaml \
    up -d --no-deps --no-build --pull never --force-recreate api
  ```
  Do not omit the renderer overlay, recreate renderer/CodeAPI/admin/DBs, or run `down`. After Task0's startup, Office/interpreter services remain exactly as restored; no further interpreter Compose command is needed.
- [x] **Bounded deployed verification (deadline180s).** Require new API container image ID = audited candidate ID. Run the same synthetic probe using `docker exec -i <actual-api-container-id> node - < probe.js`; do not mount/copy it into the app or supply credentials. Confirm statuses: chat root and `/api/config` at `http://127.0.0.1:3080`200; admin `http://127.0.0.1:3000`200; CodeAPI `http://127.0.0.1:3112/v1/health`200; renderer `http://renderer:3000/health`200 from API network. Also require unauthenticated GET `/api/files/download/000000000000000000000000/00000000-0000-0000-0000-000000000000` on the app to return401, with no credentials sent. Print statuses, not response bodies. Inspect only redacted startup/error diagnostics if needed.
- [x] **Compare preservation checks.** Non-API container/image IDs unchanged; API persistent mount sources/targets unchanged; configuration hash and scoped data/agent/file invariants match baseline (or clearly explain legitimate unrelated activity). No restoration writes/deletions. Verify rollback tag still resolves to the old image. Do not claim normal-user end-to-end legal acceptance from this synthetic probe.
- [x] **If anything fails after promotion, roll back immediately** within this authorization: retag `$ROLLBACK` as `acas-librechat:local`, run the exact same API-only Compose recreation, and check old-image identity/health. If tagging changed but recreation failed, restore the tag too. Do not run the new-behavior probe expecting PASS on old code; rollback intentionally restores the old behavior. Preserve failed candidate/logs privately, report ROLLED_BACK or BLOCKED, stop. No retry loop or unrelated fixes.
- [x] **Report facts, target≤50 lines plus exact commands.** DELIVERED at `docs/superpowers/reviews/2026-12-21-output-handoff-rollout.md` — outcome DEPLOYED. Include outcome DEPLOYED/ROLLED_BACK/BLOCKED; old/new image IDs and rollback tag; changed paths/exact ignore rule; image audit results; candidate/live probe case counts/booleans; each health status; unchanged service/data/config checks; dependency-version comparison; commands/exit codes and private log paths. No credentials/scoped IDs/user text. Explicitly say no live model/browser/Lighthouse/legal benchmark. Update current status docs without overwriting historical limits; no commits/pushes.

**Done:** audited candidate actually running with deployed probe passing, only API recreated, preserved invariants and rollback, precise report written. File-order/cap fallback and general Word-acceptance limits remain as documented. Return the report path and a short factual summary; the coordinator reviews, not the human.

**Plan self-review:** five failure classes mapped to explicit gates/rollback. No application code changes or fresh inference required. Coordinator planning review only; no external deployment/security reviewer available.
