# Native document rendering — approved direction

User authorized implementing what works best, including custom integration, rather than requiring a premade/MCP solution. This is not approval for a new harness or RAG pipeline.

## Approach

Keep LibreChat v0.8.9, existing document skills/CodeAPI, and verified Gotenberg. Add a narrowly scoped native `render_document` tool. Accept only a published LibreChat `file_id`; never a model-supplied URL, host path, tenant/user ID, callback or renderer address. Reuse file authorization, storage strategies, retention and generated-file publication. Business logic belongs in `packages/api` TypeScript; Express/CJS files only wire existing services into it.

Alternatives: existing MCP wrappers need file access/publication glue plus another service; current pinned LibreChat does not implement the development MCP binary-transfer feature. OpenAPI Actions have no verified binary round-trip. Upgrading/forking the whole harness or weakening sandbox networking is unnecessary.

## First usable scope

Convert published DOCX/PPTX to a downloadable PDF through an agent call. Tool is disabled unless configured and selectable only when enabled. Fixed deployment-configured renderer origin, stable Docker service DNS, independent of the model's code sandbox. No arbitrary HTTP proxy. Office input bytes and PDF output bounded to 20 MiB each, 60-second conversion timeout, cancellation propagation, no redirects, PDF signature/content-type validation and sanitized failures. Initial formats are DOCX/PPTX only, not arbitrary LibreOffice import formats or batch conversion.

Reuse existing owner/agent ACL semantics including tenant-first denial and legacy unscoped-file behavior. Denied/not-found files must never reach storage/network. Unsupported text-only/remote-original-unavailable storage fails safely. Never expose authorization cookies, internal response bodies, paths or bytes in model text/logs. Output inherits requester tenant and retention; failed storage/publication must clean up only this attempt's object, never an existing file.

## Important source finding: output publication is not automatic

`api/server/controllers/agents/callbacks.js:createToolEndCallback` publishes image content and recognized code artifacts, not arbitrary native `{files: ...}` results. Further inspection found the existing host file-authoring opt-in (`HOST_FILE_AUTHORING_ARTIFACT_KEY`) and authenticated `writeSandboxFile` helper. A test confirms the writer already preserves Buffer bytes; it returns genuine CodeAPI session/file refs, not invented IDs. Reuse this path for PDF output so existing preflight, endpoint policies, retention, publication and graph session folding apply. Keep raw PDF/base64 out of model history/SSE; only the server-to-CodeAPI request carries bytes. Rendering consequently depends on the existing CodeAPI/RUN_CODE capability. Add native render tool to trusted code-session routing, otherwise later bash/read calls may not see its output. Verify durable attachment delivery, same-turn visibility and subsequent-turn CodeAPI access rather than assuming them.

## Deployment

Use the upstream application Dockerfile to build an optional local application image after changes/tests are ready; pinned prebuilt application does not include local code. Do not bind-mount random source/dist files into the release image. Attach only the application API to a dedicated internal rendering network via an opt-in overlay, keeping renderer unprivileged/unpublished and separate from CodeAPI networks. Use service DNS, not the smoke container's changing IP. Preserve existing authentication, keys, data, and output/egress restrictions. Keep pinned application configuration as rollback.

## Verification

TDD on authorization, conversion transport, retention/publication cleanup and discovery/config gates. Integration test must show native tool call → authorized existing file → verified PDF bytes → durable assistant attachment → authenticated download → model/code access on a subsequent turn, without user file copying. Negative tests: cross-user/tenant, disabled tool, missing file/original bytes, malformed input/type, oversize streams, redirects, timeout/cancel, invalid/truncated PDF, failed persistence and attachment delivery. Then live Qwen run and visual inspection using the existing synthetic fixtures. No general fidelity/security certification claims.

## Implementation / verification status

Native tool, shared ACL/converter, registration, existing CodeAPI publication integration and optional deployment overlay are implemented/deployed; earlier model-facing positive acceptance is in `HANDOFF.md` and `integrations/SMOKE-RESULTS.md`. Independent verification found three missing guarantees; the user-approved follow-up now fixes execute-code capability/context/selection admission, explicitly unproxied renderer transport and honest created/queued publication text. All owning suites and typecheck/lint pass; the stale skills-test mtime fixture was corrected without changing skills production logic. Fresh Qwen normal-user DOCX/PPTX/same-/next-turn and other-user-denial acceptance passes. See `integrations/RENDER-REVIEW.md` for exact results and the completed retained-file reader audit/config rollout and supported operator cleanup. No reader upgrade was required; different future replicas/rollback images must be audited, and shared sandbox caches retain their normal expiry. Docker works directly without sudo. Do not repeat converter research, assume a clean review, or silently revert either deployment overlay.
