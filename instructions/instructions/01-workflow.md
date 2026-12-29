# Execution, evidence and task transitions

## State machine
PENDING -> IN_PROGRESS -> DONE only if implementation and every mandatory acceptance check are backed by evidence.
IN_PROGRESS -> BLOCKED when a resource, dependency or access limitation prevents required validation.
IN_PROGRESS -> FAILED when a mandatory test fails and is not resolved in the session.
BLOCKED/FAILED -> IN_PROGRESS on retry with documented reason.
Optional checks may be DEFERRED with explanation; mandatory checks cannot be waived silently. DONE means verified in the declared profile, not universal production readiness.

## One task at a time
1. Read AGENTS.md, PROJECT.md, ROADMAP.md, PROGRESS.md and handoff.
2. Locate task ID, prerequisite IDs and exact phase spec. Inspect dependency evidence. If absent, task cannot be eligible.
3. Read task-linked specs and relevant code, run git status, establish baseline tests.
4. Set active task and IN_PROGRESS in PROGRESS.md. Write a short implementation checklist in handoff.
5. Implement the smallest coherent change satisfying the task. Use actual packages/APIs, confirm versions and supported signatures via installed source or official docs. Maintain backward compatibility for already verified contracts.
6. Run task acceptance checks plus targeted and relevant regression tests. Capture exact command, environment, exit code, output location, artifact hash or actual metric when applicable. Failure is evidence, not completion.
7. Record an evidence entry; update PROGRESS.md (status, pointer, next ID). Update research mapping for scientific claims and ADR for material design choices. Make a logical local commit if safe; avoid committing secrets/large weights.
8. If all mandatory checks pass, continue from the roadmap. If blocked, record reason, remediation, and prerequisites; only choose genuinely independent work. Never bypass a dependency with a stub.

## Research verification
Pin paper version and upstream commit. Record section/equation/algorithm/page and implementation path. Distinguish reproduced, adapted, proposed and unverified. Use direct source evidence; do not fill missing information from plausible memory. If inaccessible, mark blocked or continue independent setup; no false citation. Use public sources and licensing. Do not upload private data to resolve research.

## Anti-hallucination checks
- Verify filesystem paths before referencing them, inspect artifact existence and hashes.
- Confirm model download, weight loading, trainable parameter count, actual optimizer step, and changed adapter/parameter state; an API call or loss log alone is insufficient.
- Separate mock/unit tests, real CPU smoke tests, GPU tests, paper reproductions and production tests.
- Report sample size, actual metrics, config, seeds, hardware, runtime and dataset split; never reuse paper metrics as project metrics.
- Do not change or leak held-out evaluation data into training to improve scores.
- Mark unsupported or untested models/providers explicitly.
- No claims of completed code from a plan, a diagram or a TODO.
- Record blocked external calls and untested instructions; do not ask the user to re-explain available repository state.

## Session resume
Use the active task unless blocked. Verify last evidence and artifact existence; rerun only stale or necessary tests. Do not reset progress. At end record completed IDs, failures, paths, exact next ID and command/check; keep progress concise and put logs in evidence artifacts.
