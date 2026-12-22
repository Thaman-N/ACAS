# ACAS Feature Triage

Status: **recommendations for discussion, not approved scope or an implementation plan**.

Companion inventory: [features.md](features.md). IDs below refer to its feature groups. The inventory records Harvey’s features; this document records proposed ACAS decisions, evidence, and open questions.

## Basis and decision rules

- LibreChat v0.8.9 source was inspected, including projects, memory, permissions, agent approval/input handling, scheduling, retrieval, and conversation forks.
- LibreChat chat with the local Qwen server is working. Other inherited capabilities are source-inspected, not yet tested in our deployment.
- **Check installable skills, MCP servers, plugins, and external components before proposing a new implementation.** Missing from stock LibreChat does not mean we must build it.
- **Reuse:** configure/connect existing LibreChat functionality.
- **Own:** ACAS-specific behaviour we should control; not an instruction to implement parsers, databases, inference engines, or UI widgets from scratch.
- **Integrate:** use an external implementation; selection and compatibility checks remain.
- **Defer:** potentially useful, but not initial scope.
- **Skip:** no current reason to reproduce it.
- **Open:** requirements or support are insufficiently understood to decide.

Overall proposal: reuse LibreChat’s application and agent machinery; focus ACAS engineering on ingestion, retrieval, evidence, and structured analysis. Some Harvey features are separate collaboration/administration products, not merely harness settings.

## 1. Command Center

| ID | Recommendation | Reason and boundary |
| --- | --- | --- |
| 1.1 Usage analytics | Reuse + defer | Keep existing administration/usage facilities. Do not build practice-group adoption dashboards. Retrieval quality, latency, and processing metrics are a different requirement. |
| 1.2 Peer benchmarking | Skip | No population of law firms exists for meaningful adoption comparisons. Software alone does not supply the benchmark dataset. |
| 1.3 Analytics assistant | Defer | Conversational usage queries can use tools, but first need useful data and a reason for this interface. No custom ROI calculator initially. |
| 1.4 Adoption/rollout management | Reuse + skip | Reuse access configuration. Skip training recommendations, release promotion, and firm-adoption management. |
| 1.5 Platform administration | Reuse + own narrowly | Existing users, groups, roles, configuration, and audit-related code are reusable. ACAS needs collection/job/retrieval administration. Ordinary roles do not establish ethical walls. |
| 1.6 Identity/directory integration | Defer | Start with local accounts. Reuse login integrations if needed. SCIM provisioning support has not been established; SSO is not SCIM. |

Conclusion: no bespoke Command Center. Build backend operational visibility, not software-adoption analytics.

## 2. Agents

| ID | Recommendation | Reason and boundary |
| --- | --- | --- |
| 2.1 Task execution | Reuse + verify | Existing agent, subagent, schedule, background-response, and user-input machinery should be tested before adopting another harness. Enable only what the selected workflow needs. |
| 2.2 Execution controls | Reuse partially; open | Tool approvals and user-question handling exist. An editable executable-plan interface equivalent to Harvey’s is not established. Displaying a plan does not prove runtime enforcement. |
| 2.3 Model selection | Reuse | Provider/model selection works. Automatic routing and Fast/Standard modes need an actual reason before adding them. |
| 2.4 Inputs | Reuse + own + defer | Reuse uploads; own document-processing behaviour. Scanned pages/images belong with ingestion. Defer independent audio/video workflows unless selected legal work requires them. |
| 2.5 Outputs/document work | Integrate + own evidence | Reuse artifacts/file delivery and integrate generation tools/skills. Own the evidence supplied to outputs. Existing DOCX/redlining tools are candidates; no implementation choice or successful integration is established. |
| 2.6 Agent Builder | Reuse partially | Reuse configuration, instructions, files, tools, and reusable instruction bundles. No second agent editor. Conversational creation and diagram editing are not established equivalents. |
| 2.7 Context/resources | Own + integrate | Collections, precedents, playbooks, and retrieval tools are central. Reuse MCP/tools and selected external sources rather than every named enterprise connector. |
| 2.8 Sharing/governance | Reuse + verify boundaries | Reuse agent permissions/sharing; enforce document access in ACAS too. Firm approvals, ethical walls, and all advertised enterprise controls are not automatically covered. |
| 2.9 Surfaces | Reuse + defer | Use web. Defer Word/Outlook add-ins and native mobile apps. |
| 2.10 Agents vs Workflows | Reuse; no visual builder initially | Existing agents plus defined backend jobs can implement repeatable work without a drag-and-drop editor. |
| 2.11 Legal task examples | Open; choose demonstrations | Contract review, deposition analysis, SEC benchmarking, and litigation strategy are distinct workflows. Accepting their prompts is not proof of supporting all of them. |

### File-generation boundary

Do not write a DOCX/PPTX engine. Evaluate existing tools and skills for template preservation, editing existing documents, actual Word revisions, evidence/references, and the required runtime. Tool candidates are recorded below. General file creation and tracked-change editing are different capabilities, but both may be reusable.

## 3. Vault

| ID | Recommendation | Reason and boundary |
| --- | --- | --- |
| 3.1 Storage/organization | Reuse infrastructure + own lifecycle | Reuse upload/storage. Own collections, document identity/versioning, processing state, metadata, indexing, updates, and deletion. Whether Projects supplies enough UI remains open. |
| 3.2 Collection analysis | Own | Collection search, evidence selection, cited answers, comparison, and downstream analysis are central. Reuse chat/model connections. |
| 3.3 Review Tables in Vault | Same work as section 6 | Not a second implementation. |
| 3.4 Repository connectors | Defer + integrate selectively | Start with direct uploads. Evaluate existing Drive/SharePoint/folder connectors if needed. Access to iManage/NetDocuments/Ansarada test systems is not established. |
| 3.5 Sharing/access | Reuse + own enforcement | Preserve account isolation; enforce collection/document authorization in the backend. Shared roles/download restrictions require decisions and are not implied by chat sharing. |
| 3.6 Knowledge bases | Own domain, reuse storage | Approved precedents/playbooks can be collections plus metadata. Full publication/approval workflows are optional, not assumed. |
| 3.7 Cross-surface availability | Reuse + defer | Same backend for web chat/agents. Defer add-ins/native apps. |
| 3.8 Legal examples | Open; overlapping applications | Clause finding, precedent retrieval, and comparison fit this backend. Discovery and procedural history need suitable structures and evaluation examples. |

### Retrieval versus exhaustive review

- “What does this collection say about assignment?” can use retrieval.
- “List every agreement requiring consent” requires collection-wide processing and coverage tracking.
- Do not treat top-k retrieval as exhaustive review.
- The hierarchy remains undecided: matter → folders → documents, or collections → documents.

## 4. Spaces

| ID | Recommendation | Reason and boundary |
| --- | --- | --- |
| 4.1 Workspace contents | Reuse partially; open | Projects provides instructions/files/conversations. The inspected schema is user-owned, not an established shared multi-party matter workspace. It may still meet our initial organization needs. |
| 4.2 Shared work | Reuse partially + defer | Reuse shared agents/prompts where supported. Collaborative editing, self-service, intake, and shared matter resources are additional behaviours. |
| 4.3 Library/resource organization | Reuse + own narrowly | Reuse navigation; add collection/document browsing and review-table entry points where needed. Do not reproduce the whole library screen first. |
| 4.4 Resource permissions | Reuse + own narrowly | Existing ACL machinery is useful. Collections/findings need compatible authorization. Exact view/edit/run semantics and party-view previews remain unverified. |
| 4.5 Cross-organization access | Defer | Separate organizations, bilateral approvals, guests, and regional ownership form a substantial collaboration product. |
| 4.6 Protecting expertise | Defer; open | Run-only use may partly map to agent roles; instruction/configuration exposure has not been verified. Do not claim hidden-methodology sharing yet. |
| 4.7 Ethical walls | Defer integrations | No Intapp/iManage synchronization initially. Ordinary document isolation remains necessary but is not an enterprise ethical-wall implementation. |
| 4.8 Analytics/auditing | Reuse + own operational events | Reuse logs/audits as applicable; record ingestion, document versions, retrieval, and review events. Defer external-collaboration analytics. |
| 4.9 Workflow editor | Skip initially | Existing agents and backend operations suffice unless users need workflow composition. Evaluate existing editors before any later build. |
| 4.10 Legal examples | Open; mostly duplicates | Precedents/NDA review/diligence belong to document/review features. Approval chains and cross-party work do not follow automatically. |

Conclusion: try Projects before inventing Spaces, without calling them equivalent.

## 5. Memory

| ID | Recommendation | Reason and boundary |
| --- | --- | --- |
| 5.1 Remembered information | Reuse | Existing personal/agent-partitioned memory is a candidate for working preferences. No new memory service. |
| 5.2 Creating/applying memories | Reuse + verify | Test persistence/application in the selected agent path. Plain local-model chat does not establish it. |
| 5.3 Management/visibility | Reuse partially | List/create/edit/delete UI/API exists. Import/export and per-response influence indicators are not established equivalents. |
| 5.4 Coverage | Reuse web; defer other surfaces | Use existing coverage in our chosen web/agent flow; no add-in/native work. |
| 5.5 Administration/privacy | Reuse + clarify policy | Reuse role checks/user-scoped storage. Verify administrator visibility and deployment/provider behaviour before adopting Harvey’s exact promises. |
| 5.6 Example preferences | Configuration | Numbering, British English, citation style, and risk ordering are instructions, not individual subsystems. |

Memory should remain an inherited optional feature, not the main engineering effort. Keep personal preferences, matter instructions, and review playbooks separate; a client-specific negotiating position should not silently become a global preference.

## 6. Review Tables

Strong candidate for substantial ACAS functionality beyond conversational retrieval; inclusion is not approved yet.

| ID | Recommendation | Reason and boundary |
| --- | --- | --- |
| 6.1 Table creation | Own + reuse/integrate components | Define review/extraction jobs over documents/questions. Reuse UI/job infrastructure. No equivalent persistent review-table product was established in LibreChat. Search reusable external backends before implementing one. |
| 6.2 Columns/fields | Own domain | Define questions, types, and validation; reuse schema/validation libraries. No spreadsheet engine. Conversational column creation can wait. |
| 6.3 Organization/navigation | Integrate | Reuse table filtering/sorting/selection/export. Automatic legal-document grouping is separate and can wait. |
| 6.4 Evidence/human review | Own | Store source-linked findings, verification state, flags, and reviewer changes. Reuse citation UI where compatible. Preserve state across reloads/reruns. |
| 6.5 Incremental updates | Own after basic review | Track document/extraction versions; process additions without silently overwriting verified work. Define invalidation/review rules for changed documents. |
| 6.6 Sources/metadata | Own basic integration + defer extras | Use collections/metadata. Defer arbitrary spreadsheet reconciliation and enterprise sync. |
| 6.7 Reuse of findings | Own interface, reuse agents/tools | Query saved findings and draft from them; trace outputs to findings and original evidence, not just another generated paragraph. |
| 6.8 Applications | Open; select one | Contract term extraction/comparison aligns with ACAS. Claims, decision tracking, and marketing compliance need different schemas/examples. |
| 6.9 Upcoming examples | Defer | Closing checklists and lease abstraction are later application templates if the underlying system proves useful. |

Core domain: **document × review question → structured finding + evidence + processing/review state**.

Distinguish supported answers, relevant language not found, ambiguity, and processing failures; do not collapse them into empty cells. No review-table backend has been selected, and no conclusion has been reached that suitable reusable implementations do not exist.

## 7. Legal Work Orchestration

| ID | Recommendation | Reason and boundary |
| --- | --- | --- |
| 7.1 Project structure | Defer beyond Projects | Existing organization first; matter templates/phases/completion belong to task management. |
| 7.2 Task creation | Defer/integrate | Do not build a generic task tracker. Integrate one if human assignments/deadlines become necessary. |
| 7.3 Assignment | Defer | Submitting extraction jobs is not the same as allocating work among lawyers/clients/agents. Currently need the former. |
| 7.4 Execution/review | Reuse + own review handoff | Existing execution plus domain review of findings/results. Defer the full matter-task lifecycle. |
| 7.5 Status tracking | Own job states; defer task states | Processing needs queued/running/failed/completed visibility, not a legal project-management product. |
| 7.6 Task-list controls | Defer | Obtain with any later task-management integration. |
| 7.7 Comments/notifications | Reuse where available + defer | Progress/failure visibility matters now. Mentions, client notifications, and task discussions can wait. |
| 7.8 Email/external collaboration | Defer | No inbox-controlled matter management or outside-counsel workspace initially. |
| 7.9 Legal examples | Open; not additional modules | These combine analysis, generation, tasks, and collaboration; supporting one part does not establish the entire workflow. |

Conclusion: reliable processing jobs, not replacement legal project-management software.

## 8. Law Firm Use Cases

These are outcomes built from previous sections, not five extra subsystems.

| ID | Recommendation | Reason and boundary |
| --- | --- | --- |
| 8.1 Research | Integrate + open | Reuse search/fetch and source-specific tools; own retrieval over ingested sources. Jurisdiction and authoritative-source access are undecided. |
| 8.2 File creation | Integrate | Existing generation tools/skills supplied with ACAS evidence/context; same work as 2.5. |
| 8.3 Document review | Own | Core candidate: collection analysis/structured review. Establish supported scale through measurements. |
| 8.4 Client collaboration | Defer | Same unresolved cross-organization requirements as section 4. |
| 8.5 Firm administration | Reuse + skip bespoke product | Existing administration plus operational metrics, not adoption benchmarking. |

## 9. In-House Team Use Cases

| ID | Recommendation | Reason and boundary |
| --- | --- | --- |
| 9.1 Business intake | Defer/integrate | Existing forms/tickets can capture requests. Routing needs an undefined taxonomy, owners, and rules. |
| 9.2 Contract review | Own analysis + integrate editing | Review against a playbook/form; produce findings/suggestions. Evaluate existing Word redlining tools before building editing functionality. |
| 9.3 Synthesis | Own evidence pipeline + integrate sources | Cited synthesis is central. Research tools do not themselves grant access to premium source collections. |
| 9.4 Horizon scanning | Defer | Reuse search/scheduling. Useful monitoring also needs feeds, change detection, deduplication, relevance, and alerts. Source/business profiles are undefined. |
| 9.5 Litigation/risk | Open; split claim | Document-supported risk findings are plausible. Litigation strategy needs a specific workflow/evaluation not yet defined. |
| 9.6 Collaboration | Reuse basic sharing; defer full workspace | Existing users/shared agents are useful, not an established multi-party matter environment. |

## Likely ACAS contribution — proposal only

### A. Document-processing backend

- Reuse parsing/OCR engines.
- Own structure, page/span provenance, metadata, document identity/versioning, deduplication, reprocessing/deletion, jobs, and visible failures.

### B. Retrieval/evidence backend

- Own collection-level retrieval, filtering/access enforcement, search/query/reranking choices, context selection, citations, and evaluations.
- Reuse embedding/reranker models and serving engines; control local serving configuration where appropriate.

### C. One initial analysis workflow

Candidates: playbook review; cross-contract extraction/comparison; legal research over selected sources. They overlap but have different retrieval and evaluation needs. Current recommendation: cross-contract extraction/comparison, followed by playbook review. This is not a user-approved selection.

### D. Engineering evidence

- Reproducible evaluations and baseline comparisons.
- Tests for updates, deletions, access boundaries, and failures.
- Quality/latency/throughput/resource measurements.
- Traces from outputs to source evidence.
- Clear setup/architecture documentation.

These serve the job-switch goal even though Harvey’s marketing inventory does not emphasize them.

## Open decisions

1. Primary workflow: playbook review, cross-contract extraction, or legal research?
2. Domain: CUAD contracts, Indian legal material, another jurisdiction, or arbitrary uploaded documents without built-in legal coverage?
3. Interface: sufficient existing Projects UI, or dedicated document browser?
4. Review Tables: first working product or next substantial feature?
5. Editing: suggested language/chat/files, or actual Word tracked changes?
6. Users: individual use first, or shared collections between accounts?

## Installable reuse candidates — follow-up research

This expands the original triage beyond vanilla LibreChat. All entries are **candidates, not selected or installed**. Documentation/repository review is not an end-to-end compatibility test. LibreChat’s public docs may describe newer/dev behaviour; compare with the pinned v0.8.9 source before installing.

### LibreChat extension mechanisms

- [Skills](https://www.librechat.ai/docs/features/skills): import instruction bundles and supporting resources; deployment skills can live under `./skill`. Scripts still need their dependencies/runtime.
- [MCP](https://www.librechat.ai/docs/features/mcp): add external tools through configured servers and Agent Builder. Existing MCP support does not require building another harness.
- [Agent Plugins](https://www.librechat.ai/docs/features/agent_plugins): experimental packages bundling skills/MCP configuration and optional hooks. Do not assume another harness’s plugin manifest installs unchanged.
- [Code Interpreter](https://www.librechat.ai/docs/features/code_interpreter): separate sandbox service for executing code and producing downloadable files. Not running in our baseline.

### Document generation and revision

- [Anthropic skills](https://github.com/anthropics/skills), especially DOCX/PPTX/PDF: candidate reusable instructions/scripts/assets. Check the individual skill’s license and required executables/libraries. Claude-specific marketplace commands are not LibreChat installation instructions.
- [SecurityRonin/docx-mcp](https://github.com/SecurityRonin/docx-mcp): advertises DOCX creation/editing, tracked revisions, comments, and structural validation. Candidate for 2.5/8.2/9.2; actual round-trip fidelity remains to test.
- Existing PowerPoint MCP implementations also exist; no particular presentation tool is selected. No need to implement a presentation engine.

### Ingestion/parsing

- [Docling MCP](https://github.com/docling-project/docling-mcp): structured document conversion with OCR/table options; local and service-backed operation. Candidate component, not automatically a replacement for LibreChat’s upload pipeline.
- We should compare direct parser/library/service use against agent-tool invocation for ingestion. MCP is an integration option, not a requirement for every internal operation.

### Research/source access

- [Free Law Project CourtListener MCP](https://github.com/freelawproject/courtlistener-mcp): source-specific legal research candidate. Relevance depends on the jurisdiction/domain selected; not selected as a default legal corpus.
- [EdgarTools](https://github.com/dgunning/edgartools): SEC filing retrieval/parsing with an MCP interface; candidate for filing/precedent research if that domain is selected.
- Existing LibreChat web search/fetch integrations remain reusable for general research.

### Follow-up checks that affect the decision

- Does the candidate run with our installed LibreChat version and local model’s tool calling?
- Can it access the intended files and return outputs through the actual container/sandbox arrangement?
- For redlining: does it preserve representative numbering, tables, comments, and revisions?
- For source tools: are the jurisdiction, authentication, and source access appropriate?
- Is the individual tool/skill license compatible with public distribution?

No tools/plugins were installed in this research step. No conclusion has been reached that unselected features require custom implementations.

## Source inspection anchors

- `api/server/routes/convos.js`: persisted conversation fork route.
- `packages/api/src/files/rag/search.ts`: current per-file search, merge, and citation metadata.
- `packages/api/src/files/rag/upload.ts`: ingestion request boundary.
- `packages/data-schemas/src/schema/chatProject.ts`: current project data model.
- `api/server/routes/memories.js` and `client/src/components/SidePanel/Memories/`: memory API/UI.
- `packages/api/src/agents/hitl/`: user questions and tool approvals.
- `api/server/routes/schedules.js`: scheduling routes.
- `packages/api/src/acl/` and `packages/api/src/admin/`: access control and administration.
