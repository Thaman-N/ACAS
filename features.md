# Harvey Feature Inventory

Research from the seven official Harvey platform pages listed below. This is a reference inventory—not the agreed scope for ACAS, an implementation plan, or a feasibility assessment.

ACAS recommendations, reuse candidates, and open questions are recorded separately in [feature-triage.md](feature-triage.md). That review includes installable skills, MCP tools, and plugins—not just stock LibreChat functionality.

For the current verified position and bounded next worker assignment, start with [NEXT.md](NEXT.md), not this inventory or historical handoff checklists.

## Evidence labels

- Unmarked bullets: explicitly described in Harvey’s page text.
- **[Screenshot]**: depicted in a product illustration, rather than fully documented in the text.
- **[Coming soon]**: preserves Harvey’s availability label at the time of inspection.
- **[User-provided excerpt]**: supplied from additional Harvey pages by the user; source URLs were not provided or independently checked.

Numbered section headings identify product areas; numbered subsection headings identify feature groups (for example, `1.1` is Usage analytics). Keep existing IDs stable when adding groups. Individual bullets are not separately numbered.

The research covered page text, FAQs, use-case captions, and accessible product screenshots. Some SVG illustrations could not be retrieved; their surrounding text was readable. Access limitations are recorded at the end. Published claims and screenshot depictions have not been independently tested.

## 1. Command Center

**Administration, adoption analytics, and management of an organization’s Harvey deployment.**

Source: https://www.harvey.ai/platform/command-center

### 1.1 Usage analytics

- Track active users.
- Track product and feature usage.
- Identify power users.
- Inspect individual-user usage.
- Break down adoption by practice group, employee role, office/location, and region.
- Use organization-specific terminology for employee attributes.

### 1.2 Peer benchmarking

- Compare adoption against similar organizations.
- Compare against the peer group’s top quartile.
- Peer comparisons consider organization size, geography, and practice focus.
- Benchmarks use aggregated, anonymized usage—not query text or uploaded files.
- Organizations can opt out of contributing, but then lose benchmark access.

### 1.3 Analytics assistant

- Ask natural-language questions about organizational usage.
- Ask about individual-user usage.
- Revisit previous analytics questions.
- Rerun previous questions.
- Extend previous questions with follow-ups.
- Generate reports, presentations, dashboards, and interactive pages.
- Create custom ROI calculators using customer-provided assumptions.

### 1.4 Adoption and rollout management

- Discover new releases and capabilities.
- Receive capability recommendations.
- Identify groups needing training or activation.
- Produce leadership updates without manually manipulating spreadsheets.
- Adjust user and role access.

### 1.5 Platform administration

- Manage users.
- Manage roles.
- Manage available models.
- Manage knowledge sources.
- Manage connectors.
- Manage ethical walls.
- Track agents.
- Access audit logs.
- Administrators have access by default; access can extend to selected roles.

### 1.6 Identity and employee-directory integration

- SCIM integration with Microsoft Entra ID.
- SCIM integration with Okta.
- Automatically provision users.
- Automatically remove users.
- Synchronize employee attributes such as title, practice area, and location.

## 2. Agents

**Configurable legal assistants that perform multi-step work using instructions, documents, sources, and tools.**

Source: https://www.harvey.ai/platform/agents

### 2.1 Task execution

- Break work into multiple steps.
- Adapt execution using the task’s instructions and context.
- Select relevant sources and tools.
- Request initial information from the user.
- Check back with the user when judgment or clarification is needed.
- Run work in the background.
- Run multiple agents/tasks in parallel.
- Schedule recurring work, including reports, updates, and reviews.

### 2.2 User control over execution

- Preview the proposed plan.
- Edit the plan.
- Adjust the scope.
- Approve the plan before execution.
- Follow execution progress.
- Review intermediate steps.
- Review outputs and their sources.

### 2.3 Execution and model selection

- Fast Mode.
- Standard Mode.
- Automatic model selection.
- Manual model selection.
- **[Screenshot]** Display the selected model alongside the agent’s other properties.

### 2.4 Input types

- Documents.
- Images.
- Video.
- Audio.

The page does not provide a complete supported-file-extension matrix.

### 2.5 Output types and document work

- Reports.
- Presentations.
- Interactive pages.
- Drafted documents.
- Edits in Word as tracked changes that users can accept or reject.
- Cited outputs with source lists.
- Logged execution steps.
- **[Screenshot]** Generated Word files.
- **[Screenshot]** Download generated files.
- **[Screenshot]** Add generated files to a Vault.
- **[Screenshot]** Separate output and source views.

### 2.6 Agent Builder

- Describe the desired outcome conversationally.
- Collaboratively draft the agent’s instructions.
- Attach reusable playbooks, files, knowledge sources, and connectors.
- Build and test agents.
- **[Screenshot]** Name and save an agent.
- **[Screenshot]** Edit formatted instructions.
- **[Screenshot]** Switch between instruction and diagram views.
- **[Screenshot]** Configure schedules.
- **[Screenshot]** Builder asks clarifying questions about templates, benchmarking, and output format.

### 2.7 Context and connected resources

- Use Vault contents.
- Use Review Tables.
- Use legal knowledge sources.
- Use precedents and playbooks.
- Use remembered preferences.
- Connect to Microsoft services and document-management systems.
- Named connected systems include iManage, NetDocuments, SharePoint, and Outlook.
- **[Screenshot]** EDGAR appears as a source.
- **[Screenshot]** Associate a conversation with a client/matter.

### 2.8 Sharing and governance

- Administrators control who can build agents.
- Administrator-approved sharing.
- Share with individuals, groups, Spaces, or the firm.
- Permissions and ethical walls apply.
- Manage agents through Command Center.
- Listed security controls include SAML SSO, audit logs, IP allow-listing, and data-lifecycle controls.
- Customer data is excluded from underlying-model training by default.

### 2.9 Available surfaces

- Web.
- Word add-in.
- Outlook add-in.
- Mobile.

### 2.10 Agent versus Workflow

Harvey explicitly distinguishes them:

- **Agent:** adapts from instructions and available context.
- **Workflow:** follows a predefined sequence assembled in a visual editor.

### 2.11 Legal tasks illustrated on the page

- Regulatory briefing/action memos.
- Deposition admissions organized by theme.
- Negotiating positions extracted from correspondence and drafts.
- Drafting updates using term sheets and precedents.
- Case-strategy synthesis and argument testing.
- Due diligence.
- Contract review against templates.
- Regulator responses.
- SEC benchmarking.

These are applications of the agent system, not necessarily separate product modules.

## 3. Vault

**Document collections, source-grounded analysis, and organizational knowledge libraries.**

Source: https://www.harvey.ai/platform/vault

### 3.1 Document storage and organization

- Store up to **100,000 documents per Vault**, as advertised.
- Store files, email correspondence, and queries.
- Upload files directly.
- Synchronize files from connected repositories.
- Organize documents into folders.
- **[Screenshot]** Browse filenames, document types, and update times.
- **[Screenshot]** Select individual documents with checkboxes.
- **[Screenshot]** View file-count and storage-size information.
- **[Screenshot]** Sort document lists.

### 3.2 Analysis across a document collection

- Ask questions across thousands of files.
- Receive answers citing underlying sources.
- Extract terms.
- Compare terms across documents.
- Draft using stored materials.
- **[Screenshot]** Start a thread using a Vault.
- **[Screenshot]** Create a Review Table from a Vault.
- **[Screenshot]** Draft a document from a Vault.
- **[Screenshot]** Run a Workflow against a Vault.

### 3.3 Review Tables within Vault

- Define columns that extract particular data points.
- Link cells to source language.
- Verify findings.
- Flag findings.
- Comment on findings.
- Assign rows to reviewers.

### 3.4 Repository connectors

Daily folder synchronization is described for:

- iManage.
- SharePoint.
- Google Drive.
- Box.
- Ansarada.

**[Coming soon]** Two-way iManage synchronization.

### 3.5 Sharing and access

- Vaults are private by default.
- Grant colleagues view, edit, or full access.
- Owners can restrict downloads.
- Collaborate on Vaults and Review Tables.
- Share externally through Spaces, subject to administrator approval.

### 3.6 Organizational knowledge bases

- Publish approved precedents, templates, policies, and playbooks.
- Govern access and editing.
- Make approved knowledge available across the organization.
- Knowledge-base queries stay in each user’s individual history.

### 3.7 Availability across Harvey

- Assistant.
- Workflows.
- Mobile.
- Word add-in.
- Outlook add-in.

### 3.8 Legal tasks illustrated

- Find change-of-control and termination provisions.
- Analyze procedural histories.
- Identify relevant court opinions.
- Share compliance knowledge.
- Retrieve precedent language.
- Organize discovery requests, responses, and emails into auditable tables.
- Conduct joint diligence and discovery.

## 4. Spaces

**Shared workspaces combining people, legal materials, reusable tools, and work product.**

Source: https://www.harvey.ai/platform/spaces

### 4.1 Workspace contents

Bring together:

- Matter background/context.
- People.
- Vaults.
- Agents.
- Workflows.
- Playbooks.
- Tasks.
- Work product.

Spaces support internal teams, collaboration between organizations, and scoped guest participation.

### 4.2 Shared work

- Ask questions using shared material.
- Collaboratively build artifacts.
- Review work product.
- Run published agents.
- Run published workflows.
- Give clients access to firm expertise through reusable tools.
- Give business teams access to legal resources and approved workflows.
- Allow business teams to submit requests.

### 4.3 Library and resource organization

- **[Screenshot]** Separate Data and Artifacts sections.
- **[Screenshot]** Shared folders/Vaults.
- **[Screenshot]** Review Tables.
- **[Screenshot]** Drafts.
- **[Screenshot]** Contributor and organization attribution.
- **[Screenshot]** Resource and user administration tabs.
- **[Screenshot]** Resource type, owner, and user counts.
- **[Screenshot]** Space-scoped querying.
- **[Screenshot]** Separate View and Run Agent actions.

### 4.4 Resource-level permissions

- View.
- Edit.
- Run.
- No access.
- Preview what another party can see.
- Threads stay private until deliberately shared.

### 4.5 Cross-organization access

- External sharing requires approval from both organizations’ administrators.
- Each organization manages its own users and roles.
- Guests receive scoped access without full-platform access.
- Shared resources remain in their owner’s workspace/region.
- Owner-controlled permissions continue to apply.

### 4.6 Protecting reusable expertise

- Share an agent or workflow with run-only access.
- Hide the underlying instructions from recipients.
- Prevent recipients from resharing it to another organization.

### 4.7 Ethical walls

- Integrations with Intapp and iManage.
- Restrict matter resources to cleared users.
- Hide restricted resources from unauthorized users.
- Synchronize ethical-wall changes, described as typically taking minutes.

### 4.8 Analytics and auditing

- Real-time activity visibility.
- Track workflow executions.
- Track use of shared resources.
- Audit access grants, sharing, queries, and approvals.
- Record events such as views, runs, exports, resource removals, and membership changes.
- Give administrators oversight across Spaces and external collaboration.

### 4.9 Workflow-editor capabilities shown here

**[Screenshot]**

- Test a workflow.
- Set access.
- Publish a workflow.
- Add file-upload inputs.
- Add selection-list inputs.
- Create conditional branches, illustrated with buyer/supplier paths.

### 4.10 Legal tasks illustrated

- Matter workspaces.
- Searchable precedent libraries.
- Joint virtual-data-room diligence.
- NDA review.
- LPA and side-letter term libraries.
- Regulatory drafting.
- Mapping requirements to policies.
- Approval routing.

**Qualification:** One invitation screenshot mentions a single external domain and full access for external invitees, while page text describes granular resource permissions. These statements should not be flattened into one universal permission rule.

## 5. Memory

**Persistent personal working preferences applied across sessions and product surfaces.**

Source: https://www.harvey.ai/platform/memory

### 5.1 Remembered information

- Drafting voice.
- Writing style.
- Formatting preferences.
- Negotiating posture.
- Risk priorities.
- Jurisdictional preferences and scope.
- Analytical approach.
- Preferred review steps.
- Professional role/background.

### 5.2 Creating and applying memories

- Set preferences upfront.
- Supply preferences during normal work.
- Reuse preferences in future sessions.
- Automatically apply relevant preferences.

### 5.3 User visibility and management

- View saved memories.
- See when a memory influenced a response.
- Add memories.
- Review memories.
- Edit memories.
- Delete memories.
- Import memories.
- Export memories.
- Ask Harvey to forget something.

### 5.4 Where Memory applies

- Web.
- Word add-in.
- Outlook add-in.
- iOS.
- Creating and running playbooks.
- Creating and running workflows.
- Creating and running custom agents.

### 5.5 Administration and privacy

- Administrators enable Memory by role.
- Individual memories are private.
- Administrators cannot view or edit individual memories.
- Memories remain subject to workspace security controls.
- Memories are not used for model training.
- Intended for reusable working preferences—not client, project, or matter details.

### 5.6 Example preferences Harvey illustrates

- Numbered lists.
- British English.
- Preferred date formats.
- Preferred terminology.
- EDGAR-first sourcing.
- Particular citation styles.
- Risk-ranked answers.
- Jurisdictional warnings.
- Specialist-team referrals.
- Privilege separation.
- Second-partner review.

These examples are remembered instructions, not proof that each is a separately enforced control.

## 6. Review Tables

**Persistent, structured document analysis with source-linked findings and human review.**

Source: https://www.harvey.ai/platform/review-tables

### 6.1 Table creation

- Create structured findings across many documents.
- Advertised analysis capacity: **10,000 files at once**.
- Have agents create document-type-specific tables.
- Start from saved team templates.
- Confirm the table before execution.
- Turn an existing table into a reusable, shared template.

### 6.2 Columns and structured fields

- Define individual extraction questions/data points as columns.
- **[Screenshot]** Column Builder.
- **[Screenshot]** Manage existing columns.
- **[Screenshot]** Text fields.
- **[Screenshot]** Numeric fields.
- **[Screenshot]** Categorical/tag-style fields.
- **[Screenshot]** Populate extracted dates, jurisdictions, contractual language, and classifications.

### 6.3 Document organization and navigation

- **[Screenshot]** Add files.
- **[Screenshot]** Group files.
- **[Screenshot]** Auto-group files.
- **[Screenshot]** Expand/collapse document groups.
- **[Screenshot]** Select rows or groups.
- **[Screenshot]** Sort.
- **[Screenshot]** Filter.
- **[Screenshot]** Rename tables.
- **[Screenshot]** Export, with a dropdown for additional options.

### 6.4 Evidence and human review

- Cite source material for findings.
- Open supporting source language from table cells.
- Mark findings verified.
- Flag findings.
- Lock checked cells against subsequent changes.
- Preserve verified work for later use.
- The Vault page additionally describes comments and row assignments.

### 6.5 Incremental updates

- Indicate when a table is stale because new files have arrived.
- Add newly available documents with one action.
- Run existing columns only on new rows.
- Reuse existing verified findings rather than restarting.
- **[Screenshot]** Display a “Files synced”/up-to-date state.

### 6.6 Sources and metadata

- Combine material from multiple Vaults.
- Import metadata from other work sources.
- Use permissioned Vault documents.
- Make newly synchronized iManage/SharePoint files available for inclusion.
- **[Screenshot]** Use an attached Excel tracker to update existing effective-date values.
- **[Screenshot]** Organize agreements into folders through a natural-language request.

### 6.7 Working with table findings

- Ask questions about a table in a thread.
- Attach a table to a custom agent.
- Reuse the same findings across colleagues, reviewers, and agents.
- Produce insights, memos, and dashboards from the table.
- **[Screenshot]** Draft a Word memo using flagged findings.
- **[Screenshot]** Cite individual table rows in that memo.

### 6.8 Applications described as current

- Compare claims portfolios.
- Extract incidents, claimed amounts, and likely outcomes.
- Track court/regulatory decisions using custom fields.
- Conduct transactional diligence.
- Analyze change-of-control terms.
- Review marketing materials against organizational guidelines.

### 6.9 Explicitly marked upcoming

- **[Coming soon] Closing checklists:** track conditions and deliverables by responsible party, with supporting sources.
- **[Coming soon] Lease abstraction:** extract lease terms, compare properties, and populate abstracts in bulk.

## 7. Legal Work Orchestration

**Task and project coordination with work assigned to both people and agents.**

Source: https://www.harvey.ai/platform/legal-work-orchestration

### 7.1 Project structure

- Organize legal work within a Space.
- Keep background, documents, people, agents, and tasks together.
- Create reusable Space Templates for recurring matters/projects.
- Group tasks into phases.
- Track completed and outstanding work.
- **[Screenshot]** Search template galleries.
- **[Screenshot]** Filter templates by practice area.
- **[Screenshot]** Expand/collapse phases.
- **[Screenshot]** View phase completion percentages.

### 7.2 Task creation and attributes

- Create tasks.
- **[Screenshot]** Task name.
- **[Screenshot]** Description/instructions.
- **[Screenshot]** Assignee.
- **[Screenshot]** Due date.
- **[Screenshot]** Status.
- **[Screenshot]** File attachments.
- **[Screenshot]** Creator attribution.

### 7.3 Assignment

Any Space member can assign work to:

- Themselves.
- Colleagues.
- Clients.
- Harvey.
- Custom agents.

### 7.4 Agent execution and review

- Agents start using the project’s documents and context.
- Return work within the same workspace.
- Hand completed work back to a lawyer.
- Show progress and results.
- Include deliverables and source citations.
- Keep final review with the lawyer.
- **[Screenshot]** Open a task in Assistant.

### 7.5 Status tracking

- Track tasks from to-do through completion.
- Record every status and assignee change in activity history.
- **[Screenshot]** To do.
- **[Screenshot]** In progress.
- **[Screenshot]** Ready for review.
- **[Screenshot]** Done.

One screenshot uses “Needs review” instead of “Ready for review”; these are depicted UI variants, not necessarily two separate states.

### 7.6 Task-list controls

**[Screenshot]**

- Filter tasks.
- Show tasks assigned to the current user.
- Add/remove filters.
- View assignee and creator columns.
- View and sort due dates.
- Change status directly from a task row.

### 7.7 Comments and notifications

- Comment on tasks.
- Mention teammates.
- Mention clients.
- Mention Harvey to request execution or review.
- Receive notifications linked to the relevant task/resource.
- **[Screenshot]** Assignment notifications.
- **[Screenshot]** Mention notifications.
- **[Screenshot]** All and Action Required notification tabs.
- **[Screenshot]** Linked files and output threads.
- **[Screenshot]** Expand a notification’s result summary.

### 7.8 Email and external collaboration

- Ask Harvey from the inbox to update tasks.
- Include clients and outside counsel in shared Spaces.
- Coordinate assignments and review across organizations.

### 7.9 Legal tasks illustrated

- M&A diligence follow-ups and closing deliverables.
- Litigation research and drafting.
- Financing conditions precedent and funding deliverables.
- Outside-counsel allocation and review.
- Quarterly filings and earnings cycles.
- Regulatory assessment, drafting, and remediation.

## 8. Law Firm Use Cases

**[User-provided excerpt]** From a page titled “How Law Firms Use Harvey”; source URL not supplied. These are use-case claims, not necessarily additional standalone product modules. Cross-references identify overlap with the platform inventory.

### 8.1 Research

- Access an advertised **1,000+ global legal data sources** and premium primary-law sources.
- Surface relevant legal authorities.
- Synthesize complex legal questions.
- Related groups: 2.7 Context and connected resources; 3.6 Organizational knowledge bases.

### 8.2 File creation

- Use agents to generate polished documents and presentations.
- Ground generated files in firm precedents and historical context.
- Related groups: 2.5 Output types and document work; 2.7 Context and connected resources.

### 8.3 Document review

- Analyze tens of thousands of contracts, filings, and exhibits, as advertised.
- Surface key risks, obligations, and inconsistencies across document sets.
- Related groups: 3.2 Analysis across a document collection; 6.4 Evidence and human review; 6.8 Applications described as current.

### 8.4 Client collaboration

- Work with clients in secure Spaces.
- The excerpt advertises participation by **over 1,000 in-house legal departments**; this is an adoption claim, not a feature or capacity guarantee.
- Related groups: 4.2 Shared work; 4.5 Cross-organization access.

### 8.5 Firm administration

- Manage organizational Harvey usage through Command Center.
- Benchmark usage.
- Track feature adoption.
- Obtain agent-generated usage insights.
- Related groups: 1.1 Usage analytics; 1.2 Peer benchmarking; 1.3 Analytics assistant.

## 9. In-House Team Use Cases

**[User-provided excerpt]** From a page titled “How In-House Teams Use Harvey”; source URL not supplied. These are use-case claims, not necessarily additional standalone product modules.

### 9.1 Business intake

- Capture legal requests from across the business.
- Automatically route requests to the appropriate product area, agent, or legal professional.
- Related groups: 4.2 Shared work; 7.3 Assignment. Automatic intake routing is explicitly added by this excerpt, rather than established by those earlier groups alone.

### 9.2 Contract review

- Review contracts against a preferred playbook, form, or template.
- Receive drafting suggestions.
- Implement suggestions as tracked changes.
- Related groups: 2.5 Output types and document work; 2.7 Context and connected resources; 2.11 Legal tasks illustrated on the page.

### 9.3 Information synthesis

- Synthesize contract implications, regulatory updates, and key findings.
- Provide verifiable text-level citations.
- Advertised coverage: **1,000+ legal knowledge sources**, with EDGAR and LexisNexis named as examples.
- Related groups: 2.7 Context and connected resources; 3.2 Analysis across a document collection; 8.1 Research.

### 9.4 Horizon scanning

- Track evolving regulatory and legislative changes.
- Analyze those changes to assess business impact.
- Advertised coverage: **12,000+ sources** and **100+ jurisdictions**.
- Related groups: 2.1 Task execution; 8.1 Research. This excerpt explicitly describes ongoing horizon scanning; source access or recurring execution alone does not establish that complete capability.

### 9.5 Litigation and risk management

- Surface potential liabilities and risks across large document sets in Vault.
- Use identified risk signals to inform litigation strategy.
- Related groups: 2.11 Legal tasks illustrated on the page; 3.2 Analysis across a document collection; 6.8 Applications described as current.

### 9.6 Collaboration

- Work with internal business partners in secure Spaces.
- Work with outside counsel in secure Spaces.
- Related groups: 4.2 Shared work; 4.5 Cross-organization access; 7.8 Email and external collaboration.

## How the platform sections relate

This groups the features above; it is not a recommendation about what to build.

| Product area | Primary role |
| --- | --- |
| Vault | Documents and reusable knowledge |
| Review Tables | Structured findings extracted from those documents |
| Agents | Execution of legal work using context and tools |
| Spaces | Shared context, resources, people, and work product |
| Legal Work Orchestration | Tasks, assignments, progress, and review handoffs |
| Memory | Persistent personal working preferences |
| Command Center | Organization-wide administration and adoption visibility |

## Inspection limits

- Some Command Center, Memory, Agents, and Vault foreground SVG illustrations remained inaccessible; surrounding captions and page text were accessible.
- Accessible screenshots were marketing illustrations, not a tested account.
- Video-only content and unopened menus were not verified.
- No exhaustive model menu, supported-file-format matrix, or universal connector read/write specification was established.
- Published capacity, source-coverage, and adoption claims are Harvey’s claims, not independently measured results.
- Sections 8 and 9 come from user-provided excerpts; their source URLs were not supplied or independently checked. Coverage counts are preserved separately and should not be assumed to describe identical source collections.
- This inventory does not select features for ACAS or establish feature parity.
