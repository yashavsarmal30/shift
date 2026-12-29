-- Forward-only migration 0002 (schema version 3): Phase 08 production serving,
-- distributed worker leases, token expiry/revocation, inference metrics,
-- modular domain adapter library, canary observations, and ephemeral session LoRAs.

ALTER TABLE jobs ADD COLUMN IF NOT EXISTS worker_id TEXT;
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ;
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS heartbeat_at TIMESTAMPTZ;
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS attempts INTEGER NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS idx_jobs_claimable
    ON jobs (status, lease_expires_at, created_at);

ALTER TABLE principals ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ;
ALTER TABLE principals ADD COLUMN IF NOT EXISTS revoked_at TIMESTAMPTZ;

CREATE TABLE IF NOT EXISTS inference_metrics (
    request_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL DEFAULT 'default',
    slot TEXT NOT NULL DEFAULT 'default',
    serving_id TEXT NOT NULL,
    route_kind TEXT NOT NULL DEFAULT 'base',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    streamed BOOLEAN NOT NULL DEFAULT FALSE,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_inference_metrics_tenant_created
    ON inference_metrics (tenant, created_at DESC);

CREATE TABLE IF NOT EXISTS domain_adapters (
    tenant TEXT NOT NULL,
    domain TEXT NOT NULL,
    candidate_id TEXT NOT NULL REFERENCES artifacts(candidate_id),
    adapter_sha256 TEXT NOT NULL,
    previous_candidate_id TEXT,
    description TEXT NOT NULL DEFAULT '',
    keywords_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    composition_allowlist_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    canary_candidate_id TEXT,
    canary_traffic_pct INTEGER NOT NULL DEFAULT 0,
    shadow_candidate_id TEXT,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant, domain)
);

CREATE TABLE IF NOT EXISTS session_adapters (
    session_id TEXT NOT NULL,
    tenant TEXT NOT NULL,
    adapter_path TEXT NOT NULL DEFAULT '',
    adapter_sha256 TEXT NOT NULL DEFAULT '',
    base_model_id TEXT NOT NULL,
    base_revision TEXT NOT NULL,
    steps_used INTEGER NOT NULL DEFAULT 0,
    max_steps INTEGER NOT NULL DEFAULT 12,
    ttl_seconds INTEGER NOT NULL DEFAULT 1800,
    expires_at TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    graduated_candidate_id TEXT,
    proposal_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_by TEXT NOT NULL DEFAULT 'system',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant, session_id)
);

CREATE INDEX IF NOT EXISTS idx_session_adapters_expiry
    ON session_adapters (status, expires_at);

CREATE TABLE IF NOT EXISTS canary_observations (
    obs_id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    domain TEXT NOT NULL,
    slot_role TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    error BOOLEAN NOT NULL DEFAULT FALSE,
    score DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_canary_obs_tenant_domain
    ON canary_observations (tenant, domain, created_at DESC);
