"""Python SDK client mapping directly to Shift REST API endpoints."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable


class ShiftApiError(RuntimeError):
    """Raised when the Shift REST API returns an error status."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message


class _ResourceGroup:
    def __init__(self, client: "ShiftClient") -> None:
        self._client = client


class _ModelsAPI(_ResourceGroup):
    def register(
        self,
        *,
        model_id: str,
        revision: str,
        provider_kind: str = "local_causal_lm",
        trainable: bool = True,
        snapshot_path: str | None = None,
        safetensors_sha256: str | None = None,
        license_name: str = "Apache-2.0",
    ) -> dict[str, Any]:
        return self._client.request(
            "POST",
            "/api/v1/models",
            {
                "model_id": model_id,
                "revision": revision,
                "provider_kind": provider_kind,
                "trainable": trainable,
                "snapshot_path": snapshot_path,
                "safetensors_sha256": safetensors_sha256,
                "license": license_name,
            },
        )

    def list(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self._client.request("GET", f"/api/v1/models?limit={limit}&offset={offset}")["items"]


class _DatasetsAPI(_ResourceGroup):
    def ingest(self, *, name: str, root_dir: str, license_name: str = "MIT") -> dict[str, Any]:
        return self._client.request(
            "POST",
            "/api/v1/datasets/ingest",
            {"name": name, "root_dir": root_dir, "license": license_name},
        )

    def list(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self._client.request("GET", f"/api/v1/datasets?limit={limit}&offset={offset}")[
            "items"
        ]


class _ConnectorsAPI(_ResourceGroup):
    def register(self, *, connector_type: str, name: str, config: dict[str, Any]) -> dict[str, Any]:
        return self._client.request(
            "POST",
            "/api/v1/connectors",
            {"connector_type": connector_type, "name": name, "config": config},
        )

    def list(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self._client.request("GET", f"/api/v1/connectors?limit={limit}&offset={offset}")[
            "items"
        ]

    def sync(self, connector_id: str) -> dict[str, Any]:
        return self._client.request("POST", f"/api/v1/connectors/{connector_id}/sync", {})


class _AdaptationsAPI(_ResourceGroup):
    def create(
        self,
        *,
        dataset_root: str,
        dataset_name: str,
        source_id: str,
        split: str = "train",
        max_steps: int = 4,
        max_candidates: int = 1,
        seed: int = 42,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dataset_root": dataset_root,
            "dataset_name": dataset_name,
            "source_id": source_id,
            "split": split,
            "max_steps": max_steps,
            "max_candidates": max_candidates,
            "seed": seed,
        }
        if idempotency_key:
            payload["idempotency_key"] = idempotency_key
        return self._client.request("POST", "/api/v1/jobs/adapt", payload)

    def create_trials(self, **kwargs: Any) -> dict[str, Any]:
        return self._client.request("POST", "/api/v1/jobs/trials", kwargs)

    def create_outer_loop(self, **kwargs: Any) -> dict[str, Any]:
        return self._client.request("POST", "/api/v1/jobs/outer-loop", kwargs)

    def create_sequential(self, **kwargs: Any) -> dict[str, Any]:
        return self._client.request("POST", "/api/v1/jobs/sequential", kwargs)

    def get(self, job_id: str) -> dict[str, Any]:
        return self._client.request("GET", f"/api/v1/jobs/{job_id}")

    def list(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self._client.request("GET", f"/api/v1/jobs?limit={limit}&offset={offset}")["items"]

    def cancel(self, job_id: str) -> dict[str, Any]:
        return self._client.request("POST", f"/api/v1/jobs/{job_id}/cancel", {})

    def wait(
        self, job_id: str, *, timeout: float = 300.0, poll_interval: float = 0.5
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            job = self.get(job_id)
            if job["status"] in {"succeeded", "failed", "cancelled", "interrupted"}:
                return job
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for job {job_id} (status={job['status']})")
            time.sleep(poll_interval)


class _EvaluationsAPI(_ResourceGroup):
    def get(self, eval_id: str) -> dict[str, Any]:
        return self._client.request("GET", f"/api/v1/evaluations/{eval_id}")

    def list(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self._client.request("GET", f"/api/v1/evaluations?limit={limit}&offset={offset}")[
            "items"
        ]


class _DeploymentsAPI(_ResourceGroup):
    def active(self, slot: str = "default") -> dict[str, Any] | None:
        return self._client.request("GET", f"/api/v1/deployments/active?slot={slot}")["active"]

    def promote(
        self, candidate_id: str, *, slot: str = "default", reason: str = ""
    ) -> dict[str, Any]:
        return self._client.request(
            "POST",
            "/api/v1/deployments/promote",
            {"candidate_id": candidate_id, "slot": slot, "reason": reason},
        )

    def rollback(
        self,
        *,
        slot: str = "default",
        target_candidate_id: str | None = None,
        reason: str = "rollback",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"slot": slot, "reason": reason}
        if target_candidate_id:
            payload["target_candidate_id"] = target_candidate_id
        return self._client.request("POST", "/api/v1/deployments/rollback", payload)


class ShiftClient:
    """Stdlib HTTP client for Shift REST API (supports injectable transport for tests)."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout: float = 30.0,
        transport: Callable[[str, str, dict[str, Any] | None, dict[str, str]], tuple[int, str]]
        | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self._transport = transport
        self.models = _ModelsAPI(self)
        self.datasets = _DatasetsAPI(self)
        self.connectors = _ConnectorsAPI(self)
        self.adaptations = _AdaptationsAPI(self)
        self.evaluations = _EvaluationsAPI(self)
        self.deployments = _DeploymentsAPI(self)

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if body is not None:
            headers["Content-Type"] = "application/json"

        if self._transport is not None:
            code, text = self._transport(method, path, body, headers)
        else:
            data = json.dumps(body).encode("utf-8") if body is not None else None
            req = urllib.request.Request(
                f"{self.base_url}{path}", data=data, headers=headers, method=method
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    code = int(resp.status)
                    text = resp.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                code = int(exc.code)
                text = exc.read().decode("utf-8", errors="replace")

        if code >= 400:
            try:
                detail = json.loads(text).get("detail", text)
            except json.JSONDecodeError:
                detail = text
            raise ShiftApiError(code, str(detail))
        return json.loads(text) if text else {}

    def health(self) -> dict[str, Any]:
        return self.request("GET", "/health")

    def approve_artifact(self, candidate_id: str, *, reason: str = "") -> dict[str, Any]:
        return self.request("POST", f"/api/v1/artifacts/{candidate_id}/approve", {"reason": reason})

    def reject_artifact(self, candidate_id: str, *, reason: str = "") -> dict[str, Any]:
        return self.request("POST", f"/api/v1/artifacts/{candidate_id}/reject", {"reason": reason})

    def list_artifacts(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self.request("GET", f"/api/v1/artifacts?limit={limit}&offset={offset}")["items"]

    def list_self_edits(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self.request("GET", f"/api/v1/self-edits?limit={limit}&offset={offset}")["items"]

    def list_continual_runs(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self.request("GET", f"/api/v1/continual-runs?limit={limit}&offset={offset}")["items"]

    def get_learning_policy(self) -> dict[str, Any]:
        return self.request("GET", "/api/v1/learning-policy")

    def update_learning_policy(self, policy: dict[str, Any]) -> dict[str, Any]:
        return self.request("PUT", "/api/v1/learning-policy", policy)

    def evaluate_decision(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/api/v1/decisions/evaluate", payload)

    def list_audit(self, *, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self.request("GET", f"/api/v1/audit?limit={limit}&offset={offset}")["items"]

    def submit_feedback(
        self, *, source_id: str, title: str, text: str, authorized: bool = True
    ) -> dict[str, Any]:
        return self.request(
            "POST",
            "/api/v1/feedback",
            {"source_id": source_id, "title": title, "text": text, "authorized": authorized},
        )

    def review_feedback(self, feedback_id: str, *, status: str, note: str = "") -> dict[str, Any]:
        return self.request(
            "POST", f"/api/v1/feedback/{feedback_id}/review", {"status": status, "note": note}
        )

    def chat_completions(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 48,
        slot: str = "default",
        stream: bool = False,
        session_id: str | None = None,
        domain: str | None = None,
        ephemeral: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "slot": slot,
            "stream": stream,
            "ephemeral": ephemeral,
        }
        if session_id:
            payload["session_id"] = session_id
        if domain:
            payload["domain"] = domain
        return self.request("POST", "/v1/chat/completions", payload)

    def list_routes(self) -> dict[str, Any]:
        return self.request("GET", "/api/v1/routes")

    def upsert_route(self, domain: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("PUT", f"/api/v1/routes/{domain}", payload)

    def rollback_route(self, domain: str, *, reason: str = "rollback") -> dict[str, Any]:
        return self.request("POST", f"/api/v1/routes/{domain}/rollback", {"reason": reason})

    def preview_route(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/api/v1/routes/preview", payload)

    def get_route_canary(self, domain: str) -> dict[str, Any]:
        return self.request("GET", f"/api/v1/routes/{domain}/canary")

    def list_sessions(self, *, include_inactive: bool = False) -> list[dict[str, Any]]:
        flag = "true" if include_inactive else "false"
        return self.request("GET", f"/v1/sessions?include_inactive={flag}")["items"]

    def adapt_session(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", f"/v1/sessions/{session_id}/adapt", payload)

    def delete_session(self, session_id: str) -> dict[str, Any]:
        return self.request("DELETE", f"/v1/sessions/{session_id}")

    def graduate_session(self, session_id: str) -> dict[str, Any]:
        return self.request("POST", f"/v1/sessions/{session_id}/graduate", {})

    def cache_stats(self) -> dict[str, Any]:
        return self.request("GET", "/api/v1/cache/stats")
