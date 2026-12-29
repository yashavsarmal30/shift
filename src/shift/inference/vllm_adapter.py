"""Optional vLLM multi-LoRA serving adapter behind Shift's ModelProvider protocol."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from shift.inference.provider import (
    ModelCapability,
    ProviderError,
    UnsupportedTrainingError,
)


class VLLMMultiLoRAProvider:
    """Opt-in client for a vLLM OpenAI-compatible server with dynamic LoRA loading.

    Never contacts any network endpoint unless `allow_network=True` is explicitly passed.
    """

    def __init__(
        self,
        base_url: str,
        *,
        model_id: str,
        revision: str = "vllm-runtime",
        api_key: str | None = None,
        allow_network: bool = False,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.revision = revision
        self.api_key = api_key
        self.allow_network = allow_network
        self.timeout = timeout
        self.capabilities = ModelCapability(
            trainable=False,
            local_weights=False,
            supports_lora=True,
            supports_full_ft=False,
            provider_kind="vllm_multi_lora",
        )

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        if not self.allow_network:
            raise ProviderError("VLLMMultiLoRAProvider requires allow_network=True (opt-in).")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except (urllib.error.HTTPError, OSError, json.JSONDecodeError) as exc:
            raise ProviderError(f"vLLM request {path} failed: {exc}") from exc

    def assert_trainable(self) -> None:
        raise UnsupportedTrainingError(
            "VLLMMultiLoRAProvider is a serving backend; run training in a Shift worker."
        )

    def count_parameters(self) -> dict[str, int]:
        return {"total_params": 0, "trainable_params": 0, "param_bytes": 0}

    def load_lora_adapter(self, lora_name: str, lora_path: Path) -> dict[str, Any]:
        return self._post(
            "/v1/load_lora_adapter",
            {"lora_name": lora_name, "lora_path": str(lora_path.expanduser().resolve())},
        )

    def unload_lora_adapter(self, lora_name: str) -> dict[str, Any]:
        return self._post("/v1/unload_lora_adapter", {"lora_name": lora_name})

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 48,
        temperature: float = 0.0,
        seed: int = 42,
        lora_name: str | None = None,
    ) -> str:
        payload = {
            "model": lora_name or self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "seed": seed,
        }
        data = self._post("/v1/chat/completions", payload)
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("vLLM returned empty choices")
        return str(choices[0].get("message", {}).get("content", ""))
