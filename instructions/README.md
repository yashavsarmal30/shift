# Shift — AI development instruction pack

This is a structured implementation brief for an AI coding agent such as ChatGPT Astra. It contains instructions, not the implemented ML platform. No experiment, benchmark, model training or release is claimed complete.

## Use
1. Extract the archive into the intended project workspace (or copy the contents into an empty repository root). If already working in a repo, merge instructions without deleting existing files. Preserve existing AGENTS.md and merge explicitly if present.
2. Open the workspace in Astra with terminal/file access.
3. Paste the prompt below. Grant only the access required to execute the development tasks.
4. At the end of each coding session retain PROGRESS.md, state/, docs/research/, docs/adr/, code and evidence artifacts in the repository. Start subsequent sessions from the resume prompt.

### First prompt
> Read AGENTS.md, PROJECT.md, ROADMAP.md and PROGRESS.md at the repository root. Follow the task-routing rules. Start the first eligible task, read only its linked specifications, implement and validate it in this environment, record actual evidence and update the progress/handoff files. Continue through eligible tasks while resources permit. Never invent results, skip dependency gates, or replace training with simulations. Do not stop after planning.

### Resume prompt
> Resume Shift from AGENTS.md, PROGRESS.md and state/HANDOFF.md. Verify the current artifacts, evidence and git state; continue the active task or the earliest eligible pending task. Do not repeat completed work without a documented reason. Record actual checks, blockers and the next task.

### Recovery prompt
> Inspect state/BLOCKERS.md, state/EVIDENCE.md and PROGRESS.md. Resolve the active blocker using the relevant phase specification; run the checks that previously failed. If unresolved, mark the task BLOCKED and preserve evidence; only take independent eligible tasks.

## Structure
- AGENTS.md: universal operating rules loaded every session.
- PROJECT.md: product goals and architecture boundaries.
- ROADMAP.md: phase dependency graph and task index.
- PROGRESS.md: canonical task queue initialized to pending.
- instructions/: domain-specific requirements, read on demand.
- phases/: ordered implementation tasks with outputs and gates.
- state/: progress evidence, blockers and session handoff.
- docs/research/: living research traceability.
- docs/adr/: architectural decision records.
- templates/: standardized evidence, ADR, research and handoff templates.

Use a clean project root or a feature branch. The name Shift is provisional. This pack does not grant permission to create a remote repository or to access restricted compute/data.
