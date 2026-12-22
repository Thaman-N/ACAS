# ACAS local baseline

## Current machine

The LibreChat v0.8.9 source and configuration are prepared. `.env` has unique generated secrets, permissions `0600`, and this machine's UID/GID. It is ignored by Git. Docker is installed and the chat UI has been opened successfully. Docker now works directly for this user without sudo (`sg docker -c '...'` is a fallback for shells with stale group membership). Native rendering's three review fixes are deployed and verified with fresh Qwen acceptance, fully green owning suites and clean typecheck/lint. Retained-file cleanup is enabled after current/pinned-rollback reader compatibility checks; the disposable fixture was erased through the supported operator tool. Audit any different rollback image before use; see [RENDER-REVIEW.md](integrations/RENDER-REVIEW.md) for verification and the shared-sandbox retention limit. Older local images may contain private env/uploads: do not publish them.

## Use the configured OpenRouter model

Open `http://localhost:3080` and refresh after a config reload.

1. Open **Settings → Data controls → Provider API keys**.
2. Find **OpenRouter**, click **Set API Key**, and enter your OpenRouter key in that dialog—not in chat or committed YAML.
3. Start a new chat; select **OpenRouter** and **`nvidia/nemotron-3.5-super-vl:free`**. INTELLECT (`prime-intellect/intellect-4:free`) remains a manually selectable alternative; there is no automatic fallback.
4. For **ACAS Documents**, open Agent Builder and change its saved provider/model to those values too. It is still pinned to Qwen until its owner does that; the ordinary chat model selector does not migrate a saved agent.

`librechat.acas.yaml` uses the standard OpenAI-compatible OpenRouter URL, `user_provided` credentials, a fixed list of those two free models and no title-generation calls. Initial catalog visibility and per-user key entry were verified through an ordinary account. After the user supplied a key, a small direct OpenRouter Nemotron request returned HTTP200 and the requested function call in2.174s; a subsequent real browser NDA03 review/redline/accepted-copy/native-PDF flow also passed its exact final-input identity and artifact checks; see [NEMOTRON.md](evals/nda/NEMOTRON.md). The imported acceptance helper still needed an XML fallback; this is one synthetic workflow, not general legal/fidelity certification. The earlier UI rate/spending error was not reproduced with Nemotron, and no account/billing limits were changed. Free-tier rate limiting may occur; no custom retry/fallback policy was added. Use synthetic documents only: this NVIDIA free endpoint explicitly warns against confidential/personal data.

To reload this YAML without rebuilding or reverting the native app image:

```bash
cd ~/ACAS
docker compose -f docker-compose.yml -f compose.acas.yaml -f integrations/compose.render-tool.yaml restart api
```

### Model context configuration

Nemotron's static `tokenConfig` advertises its verified1000000-token model window (zero free-model token rates). The existing ACAS Documents agent has **Max Context Tokens =262144**; its separate output cap remains4096. In Agent Builder this setting is under model parameters, labeled **Max Context Tokens**. Refresh before editing to avoid saving stale form state.

Do not assume a newly added model's context is recognized automatically. With `models.fetch:false` and no token metadata/agent override, this app falls back to32000; after output/headroom that was only26509 usable tokens. Supply verified model metadata or an appropriate explicit cap. The correction applies to future turns; old usage-meter events and already summarized history do not retroactively expand.

## Install Docker (Ubuntu)

Run these commands yourself; they require sudo:

```bash
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2
sudo systemctl enable --now docker
```

Docker Compose must be version 2.24.4 or newer. The commands below use `sudo docker`; Docker-group membership is not required.

## Restore this machine's existing document stack

Keep all three optional overlays; omitting them reverts the local application, Office interpreter, or embedding images. The embeddings overlay is **required**: without it the RAG service fails closed on embedding calls (it never falls back to a paid route). These commands use existing images and preserve data:

```bash
cd ~/ACAS
docker compose -f docker-compose.yml -f compose.acas.yaml -f integrations/compose.render-tool.yaml -f integrations/compose.embeddings.yaml up -d
docker compose --env-file integrations/code-interpreter/.env -p acas-code -f integrations/code-interpreter/docker-compose.yaml -f integrations/compose.codeapi.yaml -f integrations/compose.office.yaml up -d
```

The integrated renderer is internal/unpublished; the old standalone smoke renderer is no longer needed and is stopped. After reboot, upstream services without restart policies need the commands above. Qwen is an optional local fallback, not required for OpenRouter; if you choose Qwen, start it separately with your usual model-serving command when port8081 is unavailable. Do not change authentication/sandbox policy to restore services.

## Zero-billing local embeddings (Assignment E, 2026-12-21; no-text fix deployed Assignment G)

Document ingestion for the ACAS stack now embeds **locally at zero API cost** — no OpenAI/OpenRouter embedding calls are made or possible. Since Assignment G (2026-12-21), rag_api also runs the reviewed no-text-ingestion fix: supported documents with no extractable text (e.g. blank PDFs) now **fail the upload honestly** (HTTP 500 + RAG warning log) instead of being flagged `embedded: true` with zero vectors; valid documents (including PDFs with some blank pages) index normally with correct page citations.

Document ingestion for the ACAS stack is configured to embed **locally at zero API cost**: the selected route is Ollama, RAG OpenAI key variables are empty, and no paid embedding fallback is configured:

- Service `embeddings` (container `acas-embeddings`) from `integrations/compose.embeddings.yaml`: pinned `ollama/ollama:0.40.25` (`sha256:d7716607…`), model `qwen3-embedding:0.6b` (manifest `sha256:ac6da0df…`, Apache-2.0, 1024 dimensions), model cache in the named volume `acas-ollama-models` (outside the repo). No host ports; reachable only inside the project network; `cap_drop: ALL`, `no-new-privileges`, 4 GiB / 4 CPU / 256 pids; cloud features disabled (`OLLAMA_NO_CLOUD=1`).
- `compose.acas.yaml` wires rag_api to it (`EMBEDDINGS_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://embeddings:11434`) and **empties the OpenAI key vars for rag_api only**, so a wrong/default branch cannot bill anyone. Your saved OpenRouter chat key is untouched.
- `librechat.acas.yaml` sets `fileConfig.vectorOwnershipTrackingStart: "2026-12-21T16:39:04Z"` — the audited cleanup cutoff that lets guarded vector deletion authorize files embedded after it.
- Private search agent: **ACAS Vault Search (Pilot)** (`agent_ePWqsKFitNScQl-KWpM85`) — select it in Agent Builder, create a Project, add PDF/DOCX files; they embed locally and the agent's `file_search` tool answers with cited passages (PDF page anchors where supplied). Pilot only, not a full Vault/legal-accuracy claim.
- rag_api image: reviewed no-text-fix candidate `acas-rag-api:empty-ingestion-fix-20261221T183622Z` (image `sha256:3b20e80e…`, deployed Assignment G; rollback reference pinned `c9d23bc3…` recorded in `compose.acas.yaml` comments). Known remaining limitation (open narrow fix): `/local/embed` and `/embed-upload` still false-succeed on store *error dicts* (the deployed guard covers no-text input on all three routes); see the [G rollout report](docs/superpowers/reviews/2026-12-21-empty-ingestion-rollout.md).
- Rollback: restore the pre-edit `compose.acas.yaml`/`librechat.acas.yaml` (copies in `/home/thaman/.cache/acas-free-vault-pilot/`) and **leave rag_api stopped** — never restart it on the old default-OpenAI embedding route.

## Start a stock baseline (or roll back)

The commands in this section intentionally use the pinned stock application, without the native renderer overlay. For the current document stack, use the preceding section instead.

```bash
cd ~/ACAS
sudo docker compose -f docker-compose.yml -f compose.acas.yaml config --quiet
sudo docker compose -f docker-compose.yml -f compose.acas.yaml up -d
sudo docker compose -f docker-compose.yml -f compose.acas.yaml ps
```

- Chat: http://localhost:3080
- Admin panel: http://localhost:3000
- Only these two ports are published, both on localhost.
- Register a local account in the chat UI. Model API keys can be supplied through the UI; none have been added to this checkout.
- `librechat.acas.yaml` also retains **Qwen Local** as a fallback, model ID `qwen-27b-daslab`, using `http://host.docker.internal:8081/v1` from Docker. The host server is reachable at `http://127.0.0.1:8081/v1`. It must listen on an interface reachable from the Docker bridge (currently `0.0.0.0:8081`). No real API key is required by this server.
- After changing the Compose/configuration files, apply them with `sudo docker compose -f docker-compose.yml -f compose.acas.yaml up -d --force-recreate api`. Refresh the browser and select **Qwen Local**.
- Document ingestion on this **stock** baseline still uses the stock lite RAG service, which defaults to OpenAI embeddings. Supply a real `OPENAI_API_KEY` in `.env` and recreate the services before testing that path; a key entered only in chat does not configure this service. The ACAS document stack (previous sections) instead uses the zero-billing local embedding setup described above.

Logs and shutdown:

```bash
sudo docker compose -f docker-compose.yml -f compose.acas.yaml logs --tail=100 api rag_api
sudo docker compose -f docker-compose.yml -f compose.acas.yaml down
```

Do not use `down -v` unless you intend to delete named-volume data. Keep `.env` when restarting: changing encryption keys can make stored credentials unreadable.

## Skills and document execution

See [integrations/README.md](integrations/README.md) for installed DOCX/PPTX skills and the running upstream Code Interpreter. Actual code execution, combined-skill execution, generated-file downloads, and small document samples passed. The optional Office runner is built; live npm DOCX creation and pandoc/zip checks pass. The gateway `.rels` fix is deployed; the small two-execution Word edit passes independent download/ZIP/XML checks without repair. See the integrations README. Published-DOCX automatic cross-turn carryover passes. A separate Gotenberg service passes small-sample DOCX/PPTX conversion and actual page-image inspection; see [RENDERING-SMOKE.md](integrations/RENDERING-SMOKE.md). Native `render_document` is built into the local application image, deployed with the opt-in renderer overlay, and passes live DOCX/PPTX agent rendering, authenticated PDF download, and same-turn/next-turn sandbox access. Arbitrary-document fidelity remains unverified. Full backend/typecheck/Lighthouse and independent failure-path results are in [RENDER-REVIEW.md](integrations/RENDER-REVIEW.md); the three reported findings and approved retained-file cleanup rollout are complete; broad production/fidelity assurance remains separate. [SMOKE-RESULTS.md](integrations/SMOKE-RESULTS.md) records exact results, and [HANDOFF.md](HANDOFF.md) records the next deployment/test step.

## Work on application source

The default start command uses prebuilt, pinned images. To include local UI/backend edits, build the checked-out application and replace just the API container:

```bash
sudo docker build -t acas-librechat:local .
```

Create an ignored `docker-compose.override.yaml`:

```yaml
services:
  api:
    image: acas-librechat:local
```

Then start using all three files (repeat the build after source changes):

```bash
sudo docker compose -f docker-compose.yml -f compose.acas.yaml -f docker-compose.override.yaml up -d
```

For the optional native document-rendering build, use the prepared renderer overlay instead of a source/dist bind mount; see the build, startup, and rollback commands in [integrations/README.md](integrations/README.md). Do not deploy that overlay before building the local application image.

## Fresh clone configuration

On another machine, copy `acas.env.example` to `.env`, set `UID`/`GID` to the output of `id -u`/`id -g`, and fill every blank secret before starting:

- `CREDS_KEY`: `openssl rand -hex 32`
- `CREDS_IV`: `openssl rand -hex 16`
- `JWT_SECRET`, `JWT_REFRESH_SECRET`, `ADMIN_PANEL_SESSION_SECRET`, `MEILI_MASTER_KEY`: run `openssl rand -hex 32` separately for each.

```bash
chmod 600 .env
mkdir -p images uploads logs data-node meili_data_v1.35.1
```

Create those directories as your normal user before running Compose so Docker does not create root-owned bind mounts.

## Checks performed during preparation

- Validated the merged configuration with Docker Compose v2.39.4 (`config --quiet`).
- Verified localhost-only published ports and no published database/RAG ports.
- Verified API/RAG/database wiring and immutable application/admin/RAG image pins.
- Verified generated secret lengths, `.env` permissions, and Git exclusion.
- Confirmed the application/admin/RAG image manifests exist in the registry.

The user confirmed that the chat UI opens. Model discovery and a short non-streaming completion succeeded directly against the host model server. End-to-end LibreChat model chat and native-renderer positive acceptance were subsequently verified (see HANDOFF/SMOKE-RESULTS); the user restarted Qwen, and new ordinary-user acceptance passed after the reviewed fixes were deployed. Document ingestion remains untested.
