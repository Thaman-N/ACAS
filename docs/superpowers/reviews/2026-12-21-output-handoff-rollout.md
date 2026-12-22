# Output handoff rollout report — Assignment C

Date: 2026-12-21. **Outcome: DEPLOYED.** The reviewed output-publication fix is running in the
application; only the API container was recreated; rollback tag preserved and unused. No live model,
browser, Lighthouse or legal benchmark was run. Workhorse session; no independent reviewer available.

## Identity

- Old/running image (baseline): `sha256:8af09d894b671d1b8b6e7a4bb2977ea82f3c94b44af8628c221599778f6d9e74`
  = `acas-librechat:local` = expected previously audited image (no drift). Old API container `ead33dc64255`.
- Candidate/new image: `sha256:f3572f12588666cdfeb9475bd4e12cf75fdba28e908b2f7e44a34fb42455961b`
  (`acas-librechat:output-handoff-20261221T134422Z`, now also tagged `acas-librechat:local`).
- New API container: `bf7790857663`, image ID verified = candidate ID.
- Rollback tag: `acas-librechat:before-output-handoff-20261221T134422Z` → still resolves to the old
  image `sha256:8af09d89…` (verified post-rollout). Not needed; not used.
- Reviewed source SHA `552a09e0c96f3d336d2349c8fc9a6a248511445e43a5c6bcdbaf2869e2b2680c` verified on
  host and inside both candidate and deployed container (`/app/packages/api/src/files/code/preflight.ts`).

## Changed paths

- `.dockerignore`: one added line `evals/**/artifacts` (the single authorized hygiene edit; no other
  exclusion touched, nothing deleted/moved). Production source unchanged since Assignment B
  (`preflight.ts:164` one-condition fix, SHA above).

## Task0 — startup (authorized restoration, distinct from rollout)

Both exact stack-start commands ran exit 0 (`--no-recreate --no-build --pull never`): CodeAPI stack
(8 containers) and main stack; renderer `acas-renderer-1` started healthy. Old standalone smoke
renderer `acas-render-test-renderer-1` and Qwen were NOT started. Post-startup health: chat 3080,
admin 3000, CodeAPI 3112 all 200. Baseline captured after restoration.

## Task1 — preflight/build/audit (app untouched throughout)

- Compose `config -q`: both stacks OK. Activity check before promotion: 0 messages in last 60 min.
- Data invariants (read-only Mongo + filesystem): protected user exists=1, thread exists=1; ACAS
  Documents agent = OpenRouter / `nvidia/nemotron-3.5-super-vl:free`, tools `[render_document,
  execute_code]`, `maxContextTokens 262144`, `max_tokens 4096` (all preserved values confirmed);
  4 protected files with metadata sha256; fileCount 34, messageCount 52; primary-file hashes recorded;
  `librechat.acas.yaml` sha `0ffae802…`; `.env` files mode 600 (contents never read).
- Dependency comparison old vs candidate: node v24.22.3, npm 11.19.1, Alpine identical; apk inventory
  40/40 packages byte-identical diff; node_modules top-level count 882 = 882. No version changes.
- Bare-image audit (no mounts/env/network, server never booted): `/app/.env` exists, 0 bytes
  (intentional placeholder); `/app/integrations`, `/app/e2e/storageState.json`, `/app/.env.acas`,
  `/app/librechat.acas.yaml` all absent; `/app/uploads`, `/app/skill`, `/app/logs` empty; zero
  userId-named upload subdirs; **no evaluation `artifacts` tree** (ignore rule effective).
- Observation for coordinator: candidate contains `/app/evals` code/fixtures (13 files: scorer,
  synthetic cases/answer-key/playbook/prompt markdown, `__pycache__`; names only, no contents
  inspected) — the old image predates `evals/` entirely. No credentials or user data; the plan
  authorized only the `artifacts` exclusion. Flagging, not blocking.
- Probe (private `probe.js`, `node:assert/strict`, synthetic 4-byte buffers, no DB/network/tools):
  **candidate 6/6 PASS, exit 0** — export present; image source SHA = reviewed SHA; case1 configured
  overflow (artifact3/limit2, inspection off) → exactly 2 prepares, 2 prepared entries, no fallbacks,
  overflow neither returned nor prepared; case2 hard-count (artifact12/limit12) → 0 prepares, 12
  fallbacks (unchanged); case3 active PII pattern → rejects `content_filter_uninspectable`, 0 prepares;
  case4 per-file4/aggregate4 bytes → exactly 1 prepare, first entry prepared, second fallback.
- **Probe integrity note:** the first probe version had an await bug (async assertions not awaited);
  the old-image control exposed it (vacuous PASS). Fixed to await assertions, then re-verified:
  candidate 6/6 PASS; **old-image control exit 1** with `source_sha`, case1 and case4 FAIL (old
  all-fallback behavior confirmed: 0 prepares, both entries fallback) and case2/case3 PASS (guards
  unchanged) — the probe genuinely discriminates old vs new compiled code.

## Task2 — API-only rollout and deployed verification

- Promoted (`docker tag $CANDIDATE acas-librechat:local`) and recreated **only** `api`
  (`up -d --no-deps --no-build --pull never --force-recreate api`, exit 0; log shows only LibreChat
  recreated). One brief API interruption; no active work at the time.
- Deployed probe via `docker exec -i bf7790857663 node - < probe.js`: **6/6 PASS, exit 0**
  (same script as candidate; source SHA match inside the running container).
- Health (codes only): chat root `http://127.0.0.1:3080/` **200**; `/api/config` **200**; admin
  `http://127.0.0.1:3000/` **200**; CodeAPI `http://127.0.0.1:3112/v1/health` **200**; renderer
  `http://renderer:3000/health` from API network **200**; unauthenticated
  `/api/files/download/000000000000000000000000/00000000-0000-0000-0000-000000000000` → **401**
  (auth boundary intact, no credentials sent).
- Preservation (all identical to baseline): non-API container/image IDs **identical** (15 containers);
  API mounts **identical** (7 source→target pairs); `librechat.acas.yaml` hash **identical**; data
  invariants **identical** (user/thread/agent incl. 262144/4096, 4 files + sha256, counts 34/52);
  primary-file hashes **identical**; rollback tag resolves to old image. No restoration writes.
- Startup diagnostics: 2 error-level lines are the pre-existing `[schedules]` Redis-off scheduler
  guard — present in host-mounted `logs/error-2026-12-19.log` and `error-2026-12-20.log` (pre-rollout),
  config-determined, unrelated to this change.

## Commands (exact; exit codes in logs)

Task0: the two plan `docker compose … up -d --no-recreate --no-build --pull never` commands (exit 0/0).
Task1: `sha256sum packages/api/src/files/code/preflight.ts`; `docker compose … config -q` (0/0);
`docker tag <running-image> $ROLLBACK`; `docker build --pull=false -t "$CANDIDATE" .` (0);
`docker run --rm -i --network none --entrypoint node "$CANDIDATE" - < audit.js` (0);
`docker run --rm -i --network none --entrypoint node <image> - < probe.js` (candidate 0, old control 1).
Task2: `docker tag "$CANDIDATE" acas-librechat:local`; `docker compose -f docker-compose.yml -f
compose.acas.yaml -f integrations/compose.render-tool.yaml up -d --no-deps --no-build --pull never
--force-recreate api` (0); `docker exec -i <new-api-cid> node - < probe.js` (0); curl health checks
(codes above); read-only `mongosh` invariant queries; `diff` preservation comparisons (all empty).

Private evidence (dirs 0700/files 0600): `/home/thaman/.cache/acas-output-handoff-rollout/`
(`stamps.env`, `baseline-identity.txt`, `baseline-data-invariants.json`, `baseline-config-files.txt`,
`build-candidate.log`, `audit.js`/`audit-result.json`, `probe.js`, `probe-candidate.json`,
`probe-old-control.json`, `probe-deployed.json`, `deployed-health.txt`, `preservation-check.txt`,
`apk-old.txt`/`apk-new.txt`, `task0-*.log`, `task2-recreate.log`, `post-data-invariants.json`).

## Limitations

- No live model/browser/Lighthouse/legal benchmark; the deployed probe is synthetic and does not prove
  any model's eventual file choice or general Word revision acceptance.
- Documented limits remain: admitted-prefix ordering is order-dependent; files beyond the configured
  cap get no attachment; retained batches above the hard count (10) still degrade to all-fallback;
  transport/storage failures can still fall back per-entry.
- The `/app/evals` code/fixtures observation above is reported for coordinator decision; no unplanned
  `.dockerignore` edit was made. No commits/pushes; historical Qwen/Nemotron reports untouched.

## Coordinator review — accepted / Assignment C closed

- Confirmed the actual running API container/image and local tag match `sha256:f3572f12588666cdfeb9475bd4e12cf75fdba28e908b2f7e44a34fb42455961b`; rollback still resolves to the prior audited image. Fresh read-only spot checks: chat root, `/api/config`, CodeAPI health200.
- Read the corrected probe and candidate/deployed/old-control results. Its four asynchronous behavior checks are awaited; the old image fails case1/case4 as well as the source fingerprint, while the unchanged hard-count/inspection guards pass. The earlier vacuous probe result is superseded, not acceptance evidence.
- Independently compared recorded baseline/post data JSON, non-API identities and OS inventories: equal. Compared mount mappings after removing headings: all7 equal. `preservation-check.txt`'s initial `MOUNTS DIFFER` is a heading/blank-line mismatch, not a changed mount; normalized evidence confirms the report.
- `/app/evals` decision: all13 files byte-match their repository copies (synthetic cases/key, scorer, docs and Python caches); no artifacts tree. This is non-blocking packaging clutter, not evidence that evaluation answers were supplied to a model. Defer excluding the entire evaluation directory to a future routine build; do not launch another rebuild for this observation alone.
- **Verdict: accept the deployed count-overflow publication fix; close Assignments A/B/C.** This is a bounded reliability improvement supporting features2.5/9.2, not completion of general version selection, Word revision acceptance or legal accuracy. No new Office work is required to close this specific defect.

Review limits: preservation conclusions are scoped to recorded invariants; activity observations are not a forensic proof of every in-flight job. No fresh model/browser/Lighthouse/legal benchmark, full image-layer audit or additional deployment was performed by the coordinator. Next product milestone remains subject to scope approval.
