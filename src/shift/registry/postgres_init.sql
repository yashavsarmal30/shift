-- Complete self-hosted PostgreSQL schema for Shift registry (version 2).
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS models (
    model_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    provider_kind TEXT NOT NULL,
    revision TEXT NOT NULL,
    snapshot_path TEXT,
    safetensors_sha256 TEXT,
    trainable BOOLEAN NOT NULL,
    license TEXT NOT NULL DEFAULT 'unspecified',
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS datasets (
    dataset_version TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    name TEXT NOT NULL,
    root_dir TEXT NOT NULL,
    license TEXT NOT NULL,
    manifest_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS policies (
    policy_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    round_index INTEGER NOT NULL,
    base_model_id TEXT NOT NULL,
    base_revision TEXT NOT NULL,
    parent_policy_id TEXT,
    adapter_path TEXT,
    adapter_sha256 TEXT,
    mean_reward DOUBLE PRECISION NOT NULL,
    status TEXT NOT NULL,
    payload_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS self_edits (
    proposal_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    context_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    raw_output_hash TEXT NOT NULL,
    payload_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS artifacts (
    candidate_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    parent_model_id TEXT NOT NULL,
    parent_revision TEXT NOT NULL,
    parent_artifact_id TEXT,
    adapter_path TEXT NOT NULL,
    adapter_sha256 TEXT NOT NULL,
    adapter_bytes BIGINT NOT NULL,
    proposal_id TEXT NOT NULL,
    context_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    dataset_version TEXT NOT NULL DEFAULT '',
    policy_id TEXT NOT NULL DEFAULT 'base-policy-v0',
    state TEXT NOT NULL,
    config_json JSONB NOT NULL,
    metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    hardware_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    actor TEXT NOT NULL DEFAULT 'system',
    gates_passed BOOLEAN NOT NULL DEFAULT FALSE,
    approved_by TEXT,
    approved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS evaluations (
    eval_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    subject_id TEXT NOT NULL,
    split TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    scorer TEXT NOT NULL,
    num_correct INTEGER NOT NULL,
    num_total INTEGER NOT NULL,
    accuracy DOUBLE PRECISION NOT NULL,
    retrieval_enabled BOOLEAN NOT NULL,
    source_context_provided BOOLEAN NOT NULL,
    payload_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS continual_runs (
    run_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    dataset_version TEXT NOT NULL,
    task_order_json JSONB NOT NULL,
    mode TEXT NOT NULL,
    average_accuracy DOUBLE PRECISION NOT NULL,
    average_retention DOUBLE PRECISION,
    average_forgetting DOUBLE PRECISION,
    backward_transfer DOUBLE PRECISION,
    payload_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS learning_policies (
    tenant TEXT PRIMARY KEY,
    policy_json JSONB NOT NULL,
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS active_deployments (
    tenant TEXT NOT NULL,
    slot TEXT NOT NULL,
    candidate_id TEXT NOT NULL REFERENCES artifacts(candidate_id),
    adapter_sha256 TEXT NOT NULL,
    deployed_by TEXT NOT NULL,
    deployed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    previous_candidate_id TEXT,
    PRIMARY KEY (tenant, slot)
);

CREATE TABLE IF NOT EXISTS deployment_history (
    event_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    slot TEXT NOT NULL,
    action TEXT NOT NULL,
    from_candidate_id TEXT,
    to_candidate_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    job_type TEXT NOT NULL,
    status TEXT NOT NULL,
    idempotency_key TEXT UNIQUE,
    payload_json JSONB NOT NULL,
    result_json JSONB,
    error TEXT,
    cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
    created_by TEXT NOT NULL DEFAULT 'system',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS feedback_items (
    feedback_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    source_id TEXT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    authorized BOOLEAN NOT NULL,
    submitted_by TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    reviewed_by TEXT,
    reviewed_at TIMESTAMPTZ,
    review_note TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS connectors (
    connector_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    connector_type TEXT NOT NULL,
    name TEXT NOT NULL,
    config_json JSONB NOT NULL,
    cursor_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_synced_at TIMESTAMPTZ,
    last_sync_summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS audit_events (
    audit_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    outcome TEXT NOT NULL,
    details_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS principals (
    principal_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    role TEXT NOT NULL,
    token_sha256 TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
