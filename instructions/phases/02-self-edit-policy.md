# Phase 02 — Paper-mapped outer learning loop
Read [research](../instructions/02-research-and-licensing.md), [learning](../instructions/04-learning-engine.md), [evaluation](../instructions/06-evaluation.md).

## P02-T01 — Candidate trials
Prerequisites: P01-T05.
Generate multiple valid edits; train each isolated from same parent, score on reward split, capture failures/budget and artifacts. Implement stable configurable selection and reward.
Gate: genuine multi-candidate execution, comparable configs, selection reproducible, rejected candidates isolated; no final test leakage.

## P02-T02 — ReST-EM-style editing policy
Prerequisites: P02-T01.
Read exact research method again, document deviations; construct selected edit trajectories and perform actual supervised policy update with explicit policy versions distinct from candidate checkpoints.
Gate: selection verified, trained policy parameters actually change, new policy reloads and generates edits in another cycle; two real cycles executed or task BLOCKED. Never call ordinary task SFT outer RL.

## P02-T03 — Research-domain workflows
Prerequisites: P02-T02.
General knowledge incorporation and few-shot adaptation workflows, including domain-specific transformation/augmentation directives. Prepare paper-aligned benchmark configurations and small reproducible variants; record any dataset/hardware limitations.
Gate: actual small-profile runs for both workflows with exact paper mapping and metrics; full-scale reproduction only if run. Report negative outcomes and differences honestly.

Phase exit: real outer policy update and paper-traceable learning loops, benchmark scripts and measured evidence.
