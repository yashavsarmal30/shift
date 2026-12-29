# Administration dashboard

The live, backend-connected Shift administration console lives at [`src/shift/api/dashboard.html`](../src/shift/api/dashboard.html) and is served directly by FastAPI at `GET /dashboard` with zero Node/npm build tooling required.

Panels wired strictly to authenticated backend REST endpoints (zero fabricated charts or inert controls):
- Session identity, active deployment slot, and rollback confirmation
- Multi-job launcher (`inner_adapt`, `candidate_trials`, `outer_loop`, `sequential_adapt`) and job cancel control
- SVG loss curve (`metrics.loss_history` from persisted artifacts) and outer-policy mean reward bars (persisted `policies` records)
- Models and datasets tables
- Data connectors registration and sync trigger
- Authorized feedback submission and reviewer approve/reject queue
- Learning policy settings (`trigger_mode`, `min_quality_score`, `max_records_per_cycle`, `require_human_approval`, opt-in triggers)
- Sequential continual-learning retention/forgetting runs
- Self-edit proposal inspection table
- Candidate artifact lifecycle governance (`Approve`, `Reject`, `Promote`)
- Persisted evaluations and audit log
