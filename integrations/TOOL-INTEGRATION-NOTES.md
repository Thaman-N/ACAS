# Tool integration research — reuse-first recommendation

Status: research/recommendation, not an approved connector implementation. No connector installed or harness changed.

## User preference and recommendation

User prefers less work, existing implementations, and organized setup. Do not assume MCP is mandatory. Choose the simplest supported integration per capability/provider, not one server per individual function or one universal transport for everything.

Recommended order: existing LibreChat tool → existing skill/CLI in the allowed runtime → existing API Action if its real input/output contract fits → maintained licensed MCP server if it reduces work → smallest necessary adapter only after reuse options fail. In practice the API/MCP order is decided by available support, not ideology.

Related functions can live in one provider/server. Standardize version pins, permissions, credentials, provenance and smoke tests; do not build a generic connector framework.

## Current harness patterns checked

- Installed Pi README and complete `docs/mcp.md`: native extension tools plus built-in MCP (stdio/streamable HTTP), reusable skills/packages, deferred/codemode discovery. Do not repeat obsolete claims that current Pi has no native MCP.
- Claude Code official docs: built-in Bash/read/edit tools, skills, plugins, MCP. Not all tools use MCP.
- Hermes official docs: native registry/plugin tools, skills and toolsets, plus MCP. A toolset groups availability; it is not a transport or a package registry.
- A skill usually supplies instructions/resources, not missing runtime packages or automatic remote file transport. Host-specific plugin handlers are not drop-in LibreChat plugins.

## Discovery sources

- Official MCP Registry: https://registry.modelcontextprotocol.io/ — server metadata, not a compatibility/security certification.
- Claude Code MCP: https://code.claude.com/docs/en/mcp ; plugins: https://code.claude.com/docs/en/plugins/overview .
- Hermes tools runtime: https://hermesagent.com/docs/developer-guide/tools-runtime ; skills: https://hermesagent.com/docs/user-guide/features/skills ; plugins: https://hermesagent.com/docs/developer-guide/plugins .
- GitHub source/license/issues and package registries for verifying candidates. Web search already available in this session is sufficient for discovery; no extra discovery agent is needed.

## ACAS-specific finding: renderer file handoff is the deciding contract

Existing DOCX/PPTX skills + CodeAPI should remain unchanged. Gotenberg is a verified separate HTTP converter. Need a supported bridge for generated-file identity/bytes → conversion request → published PDF → optional model-visible page images. A filename inside the CodeAPI sandbox is not a path on an MCP server's filesystem. MCP alone does not solve this.

LibreChat OpenAPI Actions exist, but configuration-only binary multipart input and PDF-attachment output are not yet verified on our pinned build. Relevant reported failure: https://github.com/LibreChat-AI/LibreChat/discussions/10141 . General file-egress request: https://github.com/LibreChat-AI/code-interpreter/issues/6 . Do not weaken sandbox networking or assume generic HTTP requests work inside it.

Current web docs describe incoming MCP file-transfer capabilities: https://www.librechat.ai/docs/configuration/librechat_yaml/object_structure/mcp_settings . These are rolling development docs; check actual pinned source/runtime before claiming support, and distinguish incoming PDF publication from outbound sandbox file access.

Gotenberg MCP candidates inspected via web/source research:

- `avhulst/coolify-gotenberg-mcp`: local-path/URL/base64 input; JSON text results with optional base64/download metadata. Explicit license not verified. Not selected.
- `alexandreshah/gotenberg-mcp`: README declares MIT; full license text/maintenance need verification. Reads/writes server-local paths and returns text, not a native PDF attachment. Not selected.
- Pagespool: hosted connector listings do not establish a self-hostable open-source backend or fit the no-external-document-upload preference. Not selected.

No complete drop-in candidate has been established. Next: bounded file-handoff compatibility check of existing LibreChat facilities/candidates before selecting MCP vs native integration. Avoid promising either zero glue or a required custom framework.
