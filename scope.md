# ACAS Scope — What We Cut, What We Defer, What We Keep

Last updated: 2026-12-23

This document records scope decisions for the ACAS project (open-source Harvey.ai on LibreChat).
The source feature inventory is `features.md` (Harvey.ai platform sections 1–9).

---

## CUT — Not Building

### §1 Command Center (features.md §1)
**What it is:** Adoption analytics by practice group, peer benchmarking against other law firms,
ROI calculators, SCIM/Entra/Okta provisioning, platform administration.
**Why cut:** Only exists because Harvey sells to firms with 500+ lawyers. Pure corp sales tooling.
No individual lawyer or small team needs peer benchmarking or ROI calculators.

### §4 Spaces (features.md §4)
**What it is:** Shared workspaces, cross-org access, ethical walls, resource-level permissions, auditing.
**Why cut:** Harvey's collaboration product for law firms. "Ethical walls" and "shared workspace"
are rebranded access control — primitives that have existed in software for decades.
LibreChat already ships ACL schemas (`accessRole.ts`, `aclEntry.ts`, `role.ts`) and
`accessPermissions.js` with PermissionBits. Shared workspace across accounts = wiring existing
primitives, nice-to-have, **deferred** (not cut forever, but not a priority).

### §7 Work Orchestration (features.md §7)
**What it is:** Task assignment to people, status tracking, comments, notifications, email collaboration.
**Why cut:** Project management product, not legal AI. Jira/Asana exist for this.

### §2.3 Fast/Standard Modes
**What it is:** Harvey's "Fast Mode" vs "Standard Mode" toggle.
**Why cut:** This is model routing packaged as a product feature. Anyone can configure a "fast model"
endpoint/baseurl in LibreChat. Nothing for us to build.

### §2.4 Video/Audio Input
**Why cut:** Gimmicky for legal document work. Documents and images cover 99% of use cases.

### §2.5 Interactive Pages
**What it is:** Harvey-proprietary interactive document format.
**Why cut:** Not a standard format. What we render (PDF preview, extracted text, rendered DOCX)
is already "interactive" in the sense that users can click, scroll, and download.

### §2.7 Microsoft Connectors (iManage, NetDocuments, SharePoint, Outlook)
**Why cut:** Corp document management systems. SharePoint appears in LibreChat's data-provider
but wiring enterprise DMS connectors is a significant integration effort with licensing implications.
**Deferred, not cut forever** — if a plug-and-play MCP connector exists online, could revisit.

### §2.8 Sharing & Governance (SAML SSO, audit logs, IP allow-listing, data-lifecycle)
**Why cut:** Corp IT requirements. LibreChat has basic ACL primitives but enterprise SSO/auditing
is a large module. **Guaranteed defer.**

### §2.9 Word/Outlook Add-ins, Mobile
**What it is:** Microsoft Office add-ins that run inside Word/Outlook, mobile apps.
**Why cut:** These are Microsoft ecosystem extensions, not web app features. Building Office add-ins
is a separate product surface. Web is sufficient for portfolio.

### §3.4 Repository Connectors, §3.6 Organizational Knowledge Bases
**Why cut:** Enterprise DMS integration and org-wide governance. Same reasoning as §2.7.

---

## DEFER — Real Value, Not Now

### §6 / §3.3 Review Tables
**What it is:** Structured extraction tables with source-linked cells across thousands of documents.
**Why defer:** Genuine legal-AI value (due diligence), not jargon. But it's a whole product module —
structured extraction, cell-level source linking, cross-document comparison UI. Post-portfolio.

### §4 Spaces (shared workspace across accounts)
**What it is:** Multiple users sharing a workspace/project.
**Why defer:** LibreChat has ACL primitives. Wiring them into a shared-workspace UX is mostly
frontend work. Nice-to-have, not critical for single-user portfolio.

### §2.8 Access controls / sharing
**What it is:** Who can see what, admin controls.
**Why defer:** LibreChat has `aclEntry.ts`, `accessRole.ts`, `role.ts` schemas and
`accessPermissions.js` route. The primitives exist; the UX for managing them is the work.
Deferred but not dismissed — if it turns out to be simple wiring, could pull forward.

---

## KEEP — Building / Have

### §2 Agents — Mostly Have
| Sub-item | Status |
|---|---|
| 2.1 Multi-step, tools, ask user | ✅ HAVE |
| 2.1 Background, parallel, scheduling | ✅ HAVE — schedules verified 2026-12-23 |
| 2.2 Plan preview/edit/approve | ❌ MISSING — **item 4** |
| 2.2 Follow progress, review steps | ✅ HAVE |
| 2.3 Manual model selection | ✅ HAVE |
| 2.4 Documents, images | ✅ HAVE |
| 2.5 Tracked changes accept/reject | ✅ HAVE (built + deployed) |
| 2.5 Cited outputs, logged steps | ✅ HAVE |
| 2.5 Presentations output | ✅ HAVE — pptx skill verified 2026-12-23 |
| 2.6 Agent builder | ✅ HAVE (LibreChat built-in) |
| 2.6 Instruction/diagram views | ✅ HAVE — mermaid ^11.17.2 already installed |
| 2.7 Vault contents, memory | ✅ HAVE |
| 2.7 Precedents/playbooks | ❓ PARTIAL — depends on pipeline (item 7) |

### §3 Vault / Projects — Have at Working Scale
| Sub-item | Status |
|---|---|
| 3.1 Document storage, upload, browse | ✅ HAVE |
| 3.1 Folders within Projects | ✅ HAVE — tags UI built 2026-12-23 |
| 3.2 Analysis across collection (cited Q&A) | ✅ HAVE |
| 3.2 Scale (ANN index, OCR) | ❌ MISSING — **item 7** |

### §5 Memory — Have
Verified working 2026-12-23. Personal preferences persist across sessions.
Config in `librechat.acas.yaml` (uncommitted).

---

## Pending Action Items (owner-approved order)

1. ~~**Item 1** — Verify Memory~~ **DONE 2026-12-23**
2. ~~**Item 2** — §2.5 skill mechanism test~~ **DONE 2026-12-23**
3. ~~**Item 3** — Per-change accept/reject UI~~ **DONE 2026-12-23**
4. **Item 4** — Plan preview/approval UI (§2.2). **DEFERRED 2026-12-23** — see findings below.
5. ~~**Item 5** — Schedules/background verify~~ **DONE 2026-12-23** — Enabled via `interface.schedules: true` + `SCHEDULES_SINGLE_PROCESS=true`. CRUD + fire-now live-verified: created schedule, fired, agent responded, cleaned up.
6. ~~**Item 6** — Folders within Projects~~ **DONE 2026-12-23** — LibreChat already had the full tags backend (CRUD + assign + filter). Built the missing UI: TagEditDialog, menu item in ProjectChatOptions, tag badges on project rows. Deployed `acas-librechat:tag-folders-20261223T112800Z`.
7. **Item 7** — Scale + OCR (§3.2). ANN index for thousands of files, OCR for scanned PDFs.
   Naive/basic "2024 RAG tutorial" style is fine — worker-authorized.
8. ~~**Bonus** — pptx skill end-to-end test~~ **DONE 2026-12-23** — PASS. slide_text.py extracted all text from 2-slide fixture. python-pptx available in sandbox. Auto-prime + path note worked.

---

## Item 4 Findings — Plan Preview/Approval (2026-12-23)

### What LibreChat has
- **Per-tool-call approval** (`ToolApproval.tsx`): agent calls a tool → run pauses →
  user sees approve/reject/edit/respond. Modes: `ask`, `allow`, `chat`, `always`.
  Configurable per-tool via `tool_options.approval_mode`.
- **ask_user_question tool**: agent calls it, run pauses via LangGraph interrupt,
  user answers, run resumes. Used for clarifying questions.

### What LibreChat does NOT have
- **Plan-level preview/approval**: no mechanism for the agent to present a plan
  (numbered steps) and wait for approval before ANY tool executes.
- Confirmed via web search: [GitHub issue #20091](https://github.com/LibreChat-AI/LibreChat/issues/20091)
  is an **open feature request** for a "built-in plan tool for agents, shown as a
  checklist in the chat" — not yet implemented.

### What we tried
1. **Prompt-based (Option A/D)**: Updated Documents agent instructions to
   "BEFORE taking any action with tools, present your plan using the ask_user_question
   tool... Wait for the user response before proceeding." Added `ask_user_question`
   to the agent's tools array.
   **Result: FAILED.** Live test — model ignored instructions completely, went
   straight to `read_file` → `bash_tool` → done. No `ask_user_question` call.
   Prompt-based behavioral control is unreliable.

2. **Per-tool approval (Option B)**: Set `approval_mode: 'ask'` on all tools.
   **Result: not tried** — user rejected as "nuisance" (pressing approve every
   2 seconds).

### Why it failed
Plan-level approval requires **code-enforced pause/resume**, not prompt instructions.
The model optimizes for task completion and will skip optional-looking steps.

### What a proper implementation requires (Option C)
- Custom `present_plan` tool with LangGraph interrupt (like `ask_user_question`)
- SDK interrupt payload type + guard (~100 lines, external package)
- Tool definition + registration (~220 lines)
- Resume controller handling (~150 lines in already-massive file)
- Run-level wiring: checkpointer, eager execution exclusion (~30 lines)
- Frontend plan card + content part registration (~300 lines)
- Frontend resume submission (~150 lines)
- Tests (~400 lines)
- **Total: ~1,350 lines across 10+ files**

### Decision
**DEFERRED.** The feature is valuable but the cost/benefit doesn't justify the
build for a portfolio project. Revisit if:
- LibreChat implements issue #20091 natively (then we just enable it)
- The portfolio needs this specific differentiator and time permits

---

## Owner Directives (standing)

- **NO demo framing.** Build for real use, not demo scale. If it works proper, demoing is easy.
- **Pipeline work is worker-authorized** in naive/basic/working style ("2024 RAG tutorial" level).
- **No Mistral/Vibe trailers on commits.** Owner manages git personally.
- **Zero paid API calls.** Free route: `nvidia/nemotron-3.5-super-vl:free` via OpenRouter.
