"""Warm base-model + LRU SHA-256-verified multi-LoRA serving cache with SSE streaming."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

from shift.inference.provider import (
    DEFAULT_MODEL_COMMIT,
    DEFAULT_MODEL_ID,
    DEFAULT_SAFETENSORS_SHA256,
    ProviderError,
    compute_file_sha256,
    resolve_torch_device_and_dtype,
)


@dataclass(frozen=True)
class CacheStats:
    """Live telemetry counters exposed through /metrics."""

    base_model_loads: int
    adapter_cache_hits: int
    adapter_cache_misses: int
    adapter_evictions: int
    loaded_adapters: list[str]
    max_adapters: int
    device: str
    precision: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class WarmMultiLoRACache:
    """Thread-safe warm base-model + LRU multi-LoRA cache eliminating per-request reloads.

    Security invariants:
    - Base snapshot safetensors SHA-256 is verified once when loading the warm base model.
    - Every adapter directory is SHA-256 verified before entering the LRU cache.
    - Tampered adapters are rejected before touching live serving state.
    - Global base parameters stay frozen and read-only (`eval()` + `torch.no_grad()`).
    """

    def __init__(
        self,
        snapshot_dir: Path,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str = DEFAULT_MODEL_COMMIT,
        expected_safetensors_sha256: str | None = DEFAULT_SAFETENSORS_SHA256,
        max_adapters: int = 4,
        cpu_threads: int = 4,
        device: str = "cpu",
        precision: str = "fp32",
    ) -> None:
        self.snapshot_dir = snapshot_dir.expanduser().resolve()
        self.model_id = model_id
        self.revision = revision
        self.expected_safetensors_sha256 = expected_safetensors_sha256
        self.max_adapters = max(1, int(max_adapters))
        self.cpu_threads = max(1, int(cpu_threads))
        self.requested_device = device
        self.requested_precision = precision
        self._resolved_device = device
        self._resolved_precision = precision

        self._lock = threading.RLock()
        self._torch: Any = None
        self._tokenizer: Any = None
        self._base_model: Any = None
        self._peft_model: Any = None
        self._adapter_lru: OrderedDict[str, tuple[str, str]] = OrderedDict()
        # key -> (adapter_name, adapter_sha256)
        self._adapter_seq = 0
        self.base_model_loads = 0
        self.adapter_cache_hits = 0
        self.adapter_cache_misses = 0
        self.adapter_evictions = 0

    def _ensure_base_loaded(self) -> None:
        if self._base_model is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise ProviderError(
                "Serving dependencies missing. Run `uv sync --extra train`."
            ) from exc

        resolved_device, torch_dtype, resolved_prec = resolve_torch_device_and_dtype(
            torch, self.requested_device, self.requested_precision
        )
        weights = self.snapshot_dir / "model.safetensors"
        if not weights.is_file():
            raise ProviderError(f"Local snapshot missing model.safetensors: {self.snapshot_dir}")
        actual_sha = compute_file_sha256(weights)
        if self.expected_safetensors_sha256 and actual_sha != self.expected_safetensors_sha256:
            raise ProviderError(
                f"Snapshot SHA-256 mismatch: expected {self.expected_safetensors_sha256}, "
                f"got {actual_sha}"
            )
        if resolved_device == "cpu":
            torch.set_num_threads(self.cpu_threads)
        tokenizer = AutoTokenizer.from_pretrained(
            str(self.snapshot_dir),
            local_files_only=True,
            trust_remote_code=False,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        try:
            base_model = AutoModelForCausalLM.from_pretrained(
                str(self.snapshot_dir),
                dtype=torch_dtype,
                local_files_only=True,
                trust_remote_code=False,
                low_cpu_mem_usage=True,
            )
        except TypeError:
            base_model = AutoModelForCausalLM.from_pretrained(
                str(self.snapshot_dir),
                torch_dtype=torch_dtype,
                local_files_only=True,
                trust_remote_code=False,
                low_cpu_mem_usage=True,
            )
        base_model.to(resolved_device)
        base_model.eval()
        self._torch = torch
        self._tokenizer = tokenizer
        self._base_model = base_model
        self._resolved_device = resolved_device
        self._resolved_precision = resolved_prec
        self.base_model_loads += 1

    def _evict_if_needed(self) -> None:
        while len(self._adapter_lru) > self.max_adapters:
            old_key, (old_name, _) = self._adapter_lru.popitem(last=False)
            if self._peft_model is not None and hasattr(self._peft_model, "delete_adapter"):
                try:
                    self._peft_model.delete_adapter(old_name)
                except Exception:
                    pass
            self.adapter_evictions += 1

    def _activate_adapter_locked(
        self,
        adapter_path: Path | None,
        *,
        expected_sha256: str | None = None,
        secondary_adapters: tuple[tuple[Path, str | None, float], ...] = (),
    ) -> tuple[Any, bool, bool]:
        """Return (active_model, cache_hit, disable_adapter_ctx)."""
        self._ensure_base_loaded()
        if adapter_path is None:
            if self._peft_model is not None:
                return self._peft_model, True, True
            return self._base_model, True, False

        from shift.training.lora import compute_adapter_dir_digest

        resolved = adapter_path.expanduser().resolve()
        actual_sha, _ = compute_adapter_dir_digest(resolved)
        if expected_sha256 and actual_sha != expected_sha256:
            raise ProviderError(
                f"Adapter integrity failure at {resolved}: "
                f"expected {expected_sha256}, got {actual_sha}"
            )

        if not secondary_adapters:
            cache_key = f"{resolved.as_posix()}@{actual_sha}"
            if cache_key in self._adapter_lru:
                name, _ = self._adapter_lru[cache_key]
                self._adapter_lru.move_to_end(cache_key)
                self._peft_model.set_adapter(name)
                self.adapter_cache_hits += 1
                return self._peft_model, True, False

            self.adapter_cache_misses += 1
            self._adapter_seq += 1
            adapter_name = f"slot_{self._adapter_seq}"
            from peft import PeftModel  # type: ignore[import-not-found]

            if self._peft_model is None:
                self._peft_model = PeftModel.from_pretrained(
                    self._base_model,
                    str(resolved),
                    adapter_name=adapter_name,
                    is_trainable=False,
                )
            else:
                self._peft_model.load_adapter(
                    str(resolved), adapter_name=adapter_name, is_trainable=False
                )
            self._peft_model.set_adapter(adapter_name)
            self._peft_model.to(self._resolved_device)
            self._peft_model.eval()
            self._adapter_lru[cache_key] = (adapter_name, actual_sha)
            self._evict_if_needed()
            return self._peft_model, False, False

        # Allowlisted multi-adapter linear composition over the warm base model.
        comp_parts = [f"{resolved.as_posix()}@{actual_sha}"]
        entries: list[tuple[Path, str, float]] = [(resolved, actual_sha, 1.0)]
        for sec_path, sec_sha, weight in secondary_adapters:
            sr = sec_path.expanduser().resolve()
            ssha, _ = compute_adapter_dir_digest(sr)
            if sec_sha and ssha != sec_sha:
                raise ProviderError(f"Secondary adapter integrity failure at {sr}")
            comp_parts.append(f"{sr.as_posix()}@{ssha}*{weight:.2f}")
            entries.append((sr, ssha, float(weight)))
        comp_key = "comp:" + "|".join(comp_parts)
        if comp_key in self._adapter_lru:
            cname, _ = self._adapter_lru[comp_key]
            self._adapter_lru.move_to_end(comp_key)
            self._peft_model.set_adapter(cname)
            self.adapter_cache_hits += 1
            return self._peft_model, True, False

        self.adapter_cache_misses += 1
        names: list[str] = []
        weights: list[float] = []
        from peft import PeftModel  # type: ignore[import-not-found]

        for p, _, w in entries:
            self._adapter_seq += 1
            aname = f"cmp_src_{self._adapter_seq}"
            if self._peft_model is None:
                self._peft_model = PeftModel.from_pretrained(
                    self._base_model, str(p), adapter_name=aname, is_trainable=False
                )
            else:
                self._peft_model.load_adapter(str(p), adapter_name=aname, is_trainable=False)
            names.append(aname)
            weights.append(w)
        self._adapter_seq += 1
        comp_name = f"cmp_{self._adapter_seq}"
        self._peft_model.add_weighted_adapter(
            adapters=names,
            weights=weights,
            adapter_name=comp_name,
            combination_type="linear",
        )
        self._peft_model.set_adapter(comp_name)
        self._peft_model.eval()
        for n in names:
            try:
                self._peft_model.delete_adapter(n)
            except Exception:
                pass
        self._adapter_lru[comp_key] = (comp_name, actual_sha)
        self._evict_if_needed()
        return self._peft_model, False, False

    def evict_path(self, adapter_path: Path) -> bool:
        """Immediately remove any cached entries referencing an evicted/revoked adapter."""
        prefix = adapter_path.expanduser().resolve().as_posix()
        removed = False
        with self._lock:
            for key in [k for k in list(self._adapter_lru.keys()) if prefix in k]:
                old_name, _ = self._adapter_lru.pop(key)
                if self._peft_model is not None and hasattr(self._peft_model, "delete_adapter"):
                    try:
                        self._peft_model.delete_adapter(old_name)
                    except Exception:
                        pass
                self.adapter_evictions += 1
                removed = True
        return removed

    def count_tokens(self, text: str) -> int:
        with self._lock:
            if self._tokenizer is not None:
                return len(self._tokenizer.encode(text, add_special_tokens=False))
        return max(1, len(text.split())) if text.strip() else 0

    def generate(
        self,
        prompt: str,
        *,
        adapter_path: Path | None = None,
        expected_sha256: str | None = None,
        secondary_adapters: tuple[tuple[Path, str | None, float], ...] = (),
        max_new_tokens: int = 48,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> tuple[str, dict[str, Any]]:
        t0 = time.perf_counter()
        with self._lock:
            model, cache_hit, disable_ctx = self._activate_adapter_locked(
                adapter_path,
                expected_sha256=expected_sha256,
                secondary_adapters=secondary_adapters,
            )
            torch = self._torch
            torch.manual_seed(seed)
            encoded = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            input_ids = encoded["input_ids"].to(self._resolved_device)
            attention_mask = encoded["attention_mask"].to(self._resolved_device)
            do_sample = temperature > 0.0
            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": self._tokenizer.pad_token_id,
                "eos_token_id": self._tokenizer.eos_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.95
            with torch.no_grad():
                if disable_ctx:
                    with model.disable_adapter():
                        output = model.generate(**gen_kwargs)
                else:
                    output = model.generate(**gen_kwargs)
            new_tokens = output[0][input_ids.shape[1] :]
            text = str(self._tokenizer.decode(new_tokens, skip_special_tokens=True))
            meta = {
                "cache_hit": cache_hit,
                "prompt_tokens": int(input_ids.shape[1]),
                "completion_tokens": int(new_tokens.shape[0]),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "base_model_loads": self.base_model_loads,
            }
            return text, meta

    def generate_stream(
        self,
        prompt: str,
        *,
        adapter_path: Path | None = None,
        expected_sha256: str | None = None,
        secondary_adapters: tuple[tuple[Path, str | None, float], ...] = (),
        max_new_tokens: int = 48,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> Iterator[str]:
        """Yield decoded text chunks as tokens are generated."""
        try:
            from transformers import TextIteratorStreamer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ProviderError("Streaming requires transformers TextIteratorStreamer") from exc

        with self._lock:
            model, _, disable_ctx = self._activate_adapter_locked(
                adapter_path,
                expected_sha256=expected_sha256,
                secondary_adapters=secondary_adapters,
            )
            torch = self._torch
            torch.manual_seed(seed)
            encoded = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            input_ids = encoded["input_ids"].to(self._resolved_device)
            attention_mask = encoded["attention_mask"].to(self._resolved_device)
            streamer = TextIteratorStreamer(
                self._tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.0,
                "pad_token_id": self._tokenizer.pad_token_id,
                "eos_token_id": self._tokenizer.eos_token_id,
                "streamer": streamer,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.95

            err_box: list[BaseException] = []

            def _worker() -> None:
                try:
                    with torch.no_grad():
                        if disable_ctx:
                            with model.disable_adapter():
                                model.generate(**gen_kwargs)
                        else:
                            model.generate(**gen_kwargs)
                except BaseException as exc:  # pragma: no cover - surfaced to caller
                    err_box.append(exc)

            t = threading.Thread(target=_worker, daemon=True)
            t.start()
            for chunk in streamer:
                if chunk:
                    yield str(chunk)
            t.join(timeout=120.0)
            if err_box:
                raise ProviderError(f"Streaming generation failed: {err_box[0]}") from err_box[0]

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                base_model_loads=self.base_model_loads,
                adapter_cache_hits=self.adapter_cache_hits,
                adapter_cache_misses=self.adapter_cache_misses,
                adapter_evictions=self.adapter_evictions,
                loaded_adapters=list(self._adapter_lru.keys()),
                max_adapters=self.max_adapters,
                device=self._resolved_device,
                precision=self._resolved_precision,
            )
