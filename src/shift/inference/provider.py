"""Model provider abstraction separating trainable local models from inference-only APIs."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from shift.core.contracts import (
    EvaluationResult,
    QAItem,
    check_structured_answer,
    contains_gold_answer,
    normalize_answer,
    sha256_json,
    squad_token_f1,
)

DEFAULT_MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_MODEL_COMMIT = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
DEFAULT_SAFETENSORS_SHA256 = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
DEFAULT_MODEL_FILES = (
    "model.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "merges.txt",
    "vocab.json",
)


class ProviderError(RuntimeError):
    """Raised when loading, verifying, or invoking a model provider fails."""


class UnsupportedTrainingError(ProviderError):
    """Raised when training is requested on an inference-only or incompatible provider."""


@dataclass(frozen=True)
class ModelCapability:
    """Declares what operations a provider genuinely supports."""

    trainable: bool
    local_weights: bool
    supports_lora: bool
    supports_full_ft: bool
    provider_kind: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HardwareInventory:
    """Observed host compute inventory for reproducible run logs."""

    platform: str
    python_version: str
    cpu_count: int
    total_ram_bytes: int | None
    available_ram_bytes: int | None
    gpu_summary: str | None
    torch_version: str | None
    cuda_available: bool
    selected_device: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelProvider(Protocol):
    """Common interface for trainable local and inference-only model providers."""

    model_id: str
    revision: str
    capabilities: ModelCapability

    def assert_trainable(self) -> None: ...

    def count_parameters(self) -> dict[str, int]: ...

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> str: ...


def _windows_ram_bytes() -> tuple[int | None, int | None]:
    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(_MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
        return None, None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def _ram_bytes() -> tuple[int | None, int | None]:
    if sys.platform == "win32":
        return _windows_ram_bytes()
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        values: dict[str, int] = {}
        for line in meminfo.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                values[parts[0].rstrip(":")] = int(parts[1]) * 1024
        return values.get("MemTotal"), values.get("MemAvailable")
    except OSError:
        return None, None


def read_process_rss_bytes() -> int:
    """Return current process resident set size (peak/current) in bytes (0 if unavailable)."""
    try:
        import psutil  # type: ignore[import-not-found]

        info = psutil.Process().memory_info()
        return int(getattr(info, "peak_wset", info.rss))
    except ImportError:
        pass
    if sys.platform == "win32":

        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        ok = kernel32.K32GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else 0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage * 1024) if sys.platform != "darwin" else int(usage)
    except (ImportError, OSError):
        return 0


def probe_hardware() -> HardwareInventory:
    """Collect host CPU, RAM, optional GPU, and torch availability without training."""
    total_ram, avail_ram = _ram_bytes()
    gpu_summary: str | None = None
    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,memory.free",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                gpu_summary = proc.stdout.strip().splitlines()[0]
        except (OSError, subprocess.SubprocessError):
            gpu_summary = None

    torch_version: str | None = None
    cuda_available = False
    try:
        import torch  # type: ignore[import-not-found]

        torch_version = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())
    except ImportError:
        pass

    return HardwareInventory(
        platform=platform.platform(),
        python_version=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        total_ram_bytes=total_ram,
        available_ram_bytes=avail_ram,
        gpu_summary=gpu_summary,
        torch_version=torch_version,
        cuda_available=cuda_available,
        selected_device="cuda" if cuda_available else "cpu",
    )


def compute_file_sha256(path: Path) -> str:
    """Stream-compute SHA-256 hex digest of a binary file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_pinned_snapshot(
    target_dir: Path,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_MODEL_COMMIT,
    expected_safetensors_sha256: str | None = DEFAULT_SAFETENSORS_SHA256,
) -> Path:
    """Explicit opt-in download of a pinned Hugging Face safetensors snapshot."""
    try:
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ProviderError(
            "Install training dependencies (`uv sync --extra train`) to download model snapshots"
        ) from exc

    target = target_dir.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    for filename in DEFAULT_MODEL_FILES:
        dest = target / filename
        if dest.exists():
            continue
        hf_hub_download(
            repo_id=model_id,
            filename=filename,
            revision=revision,
            local_dir=str(target),
        )
    weights = target / "model.safetensors"
    if not weights.exists():
        raise ProviderError(f"Expected model.safetensors missing in {target}")
    actual_sha = compute_file_sha256(weights)
    if expected_safetensors_sha256 and actual_sha != expected_safetensors_sha256:
        raise ProviderError(
            f"SHA-256 mismatch for {weights}: expected {expected_safetensors_sha256}, "
            f"got {actual_sha}"
        )
    return target


class InferenceOnlyProvider:
    """Represents a hosted or API-only model that cannot undergo weight adaptation."""

    def __init__(self, model_id: str, revision: str = "external-api") -> None:
        self.model_id = model_id
        self.revision = revision
        self.capabilities = ModelCapability(
            trainable=False,
            local_weights=False,
            supports_lora=False,
            supports_full_ft=False,
            provider_kind="inference_only",
        )

    def assert_trainable(self) -> None:
        raise UnsupportedTrainingError(
            f"Provider {self.model_id!r} ({self.capabilities.provider_kind}) is inference-only "
            "and cannot modify model or adapter weights."
        )

    def count_parameters(self) -> dict[str, int]:
        return {"total_params": 0, "trainable_params": 0, "param_bytes": 0}

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> str:
        raise ProviderError(
            f"External inference call for {self.model_id!r} is disabled in offline mode."
        )


def format_qa_prompt(question: str) -> str:
    """Closed-book short-answer prompt containing only the question."""
    return f"Answer concisely with only the exact short answer.\nQuestion: {question}\nAnswer:"


def _extract_short_answer(generated: str) -> str:
    """Take the first non-empty line without trailing sentence punctuation."""
    for line in generated.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned.rstrip(".").strip()
    return generated.strip()


def resolve_torch_device_and_dtype(
    torch_mod: Any, requested_device: str, requested_precision: str = "fp32"
) -> tuple[str, Any, str]:
    """Validate requested device/precision against real host capabilities (no silent mock)."""
    dev = requested_device.strip().lower()
    prec = requested_precision.strip().lower()
    if dev == "auto":
        dev = "cuda" if bool(torch_mod.cuda.is_available()) else "cpu"
    if dev.startswith("cuda"):
        if not bool(torch_mod.cuda.is_available()):
            raise ProviderError(
                f"Requested device {requested_device!r}, but CUDA is not available on this host."
            )
    elif dev != "cpu":
        raise ProviderError(
            f"Unsupported device {requested_device!r}; allowed values: 'cpu', 'cuda', 'auto'."
        )

    if prec == "fp32":
        return dev, torch_mod.float32, "fp32"
    if prec == "bf16":
        if dev.startswith("cuda") and hasattr(torch_mod.cuda, "is_bf16_supported"):
            if not torch_mod.cuda.is_bf16_supported():
                raise ProviderError("Requested precision 'bf16', but CUDA GPU lacks BF16 support.")
        return dev, torch_mod.bfloat16, "bf16"
    if prec == "fp16":
        if dev == "cpu":
            raise ProviderError(
                "FP16 causal LM training/serving is unsupported on CPU; use fp32/bf16."
            )
        return dev, torch_mod.float16, "fp16"
    raise ProviderError(
        f"Unsupported precision {requested_precision!r}; allowed values: 'fp32', 'bf16', 'fp16'."
    )


class LocalCausalLMProvider:
    """Local Hugging Face CausalLM provider (offline, trust_remote_code=False)."""

    def __init__(
        self,
        snapshot_dir: Path,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str = DEFAULT_MODEL_COMMIT,
        expected_safetensors_sha256: str | None = DEFAULT_SAFETENSORS_SHA256,
        adapter_path: Path | None = None,
        cpu_threads: int = 4,
        device: str = "cpu",
        precision: str = "fp32",
        use_qlora: bool = False,
    ) -> None:
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise ProviderError(
                "Training/inference dependencies missing. Run `uv sync --extra train`."
            ) from exc

        resolved_device, torch_dtype, resolved_prec = resolve_torch_device_and_dtype(
            torch, device, precision
        )
        if use_qlora and not resolved_device.startswith("cuda"):
            raise ProviderError("QLoRA (4-bit quantization) requires a verified CUDA device.")
        snapshot = snapshot_dir.expanduser().resolve()
        weights = snapshot / "model.safetensors"
        if not weights.exists():
            raise ProviderError(f"Local snapshot missing model.safetensors: {snapshot}")
        actual_sha = compute_file_sha256(weights)
        if expected_safetensors_sha256 and actual_sha != expected_safetensors_sha256:
            raise ProviderError(
                f"Snapshot SHA-256 mismatch: expected {expected_safetensors_sha256}, "
                f"got {actual_sha}"
            )

        if resolved_device == "cpu":
            torch.set_num_threads(max(1, cpu_threads))
        self.model_id = model_id
        self.revision = revision
        self.snapshot_dir = snapshot
        self.safetensors_sha256 = actual_sha
        self.adapter_path = adapter_path.resolve() if adapter_path else None
        self.device = resolved_device
        self.precision = resolved_prec
        self.capabilities = ModelCapability(
            trainable=True,
            local_weights=True,
            supports_lora=True,
            supports_full_ft=not use_qlora,
            provider_kind="local_causal_lm",
        )
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot),
            local_files_only=True,
            trust_remote_code=False,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        load_kwargs: dict[str, Any] = {
            "dtype": torch_dtype,
            "local_files_only": True,
            "trust_remote_code": False,
            "low_cpu_mem_usage": True,
        }
        if use_qlora:
            try:
                from transformers import BitsAndBytesConfig  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ProviderError("QLoRA requires bitsandbytes + transformers support.") from exc
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            load_kwargs["device_map"] = {"": 0}
        try:
            base_model = AutoModelForCausalLM.from_pretrained(str(snapshot), **load_kwargs)
        except TypeError:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            base_model = AutoModelForCausalLM.from_pretrained(str(snapshot), **load_kwargs)
        if self.adapter_path is not None:
            from peft import PeftModel  # type: ignore[import-not-found]

            self.model = PeftModel.from_pretrained(
                base_model,
                str(self.adapter_path),
                is_trainable=False,
            )
        else:
            self.model = base_model
        if not use_qlora:
            self.model.to(resolved_device)
        self.model.eval()
        self.load_rss_bytes = read_process_rss_bytes()

    def assert_trainable(self) -> None:
        return None

    def count_parameters(self) -> dict[str, int]:
        total = 0
        trainable = 0
        param_bytes = 0
        for p in self.model.parameters():
            n = int(p.numel())
            total += n
            param_bytes += n * int(p.element_size())
            if p.requires_grad:
                trainable += n
        return {
            "total_params": total,
            "trainable_params": trainable,
            "param_bytes": param_bytes,
        }

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> str:
        torch = self._torch
        torch.manual_seed(seed)
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95
        with torch.no_grad():
            output = self.model.generate(**gen_kwargs)
        new_tokens = output[0][input_ids.shape[1] :]
        return str(self.tokenizer.decode(new_tokens, skip_special_tokens=True))


def evaluate_closed_book(
    provider: ModelProvider,
    qa_items: tuple[QAItem, ...] | list[QAItem],
    *,
    subject_id: str,
    split: str,
    dataset_version: str,
    max_new_tokens: int = 24,
    seed: int = 42,
    metadata: dict[str, Any] | None = None,
) -> EvaluationResult:
    """Evaluate a model with zero source context, zero retrieval, and greedy decoding."""
    if not qa_items:
        raise ProviderError("Cannot evaluate an empty QA split")
    t0 = time.perf_counter()
    predictions: list[dict[str, Any]] = []
    num_correct = 0
    f1_sum = 0.0
    sub_hits = 0
    structured_total = 0
    structured_pass = 0

    for item in qa_items:
        prompt = format_qa_prompt(item.question)
        raw_completion = provider.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            seed=seed,
        )
        extracted = _extract_short_answer(raw_completion)
        correct = normalize_answer(extracted) == normalize_answer(item.answer)
        tok_f1 = squad_token_f1(extracted, item.answer)
        contains = contains_gold_answer(raw_completion, item.answer)
        struct_ok = check_structured_answer(raw_completion, item.answer)
        if correct:
            num_correct += 1
        f1_sum += tok_f1
        if contains:
            sub_hits += 1
        if struct_ok is not None:
            structured_total += 1
            if struct_ok:
                structured_pass += 1
        pred_entry: dict[str, Any] = {
            "item_id": item.item_id,
            "source_id": item.source_id,
            "question": item.question,
            "reference": item.answer,
            "raw_completion": raw_completion,
            "predicted": extracted,
            "correct": correct,
            "token_f1": tok_f1,
            "contains_gold": contains,
        }
        if struct_ok is not None:
            pred_entry["structured_ok"] = struct_ok
        predictions.append(pred_entry)

    elapsed = round(time.perf_counter() - t0, 4)
    total = len(qa_items)
    meta = dict(metadata or {})
    meta.update(
        {
            "mean_token_f1": round(f1_sum / total, 6),
            "contains_gold_count": sub_hits,
            "contains_gold_rate": round(sub_hits / total, 6),
            "structured_total": structured_total,
            "structured_pass_count": structured_pass,
            "structured_pass_rate": (
                round(structured_pass / structured_total, 6) if structured_total else None
            ),
        }
    )
    decoding = {
        "temperature": 0.0,
        "do_sample": False,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
    }
    eval_id = f"eval-{sha256_json({'s': subject_id, 'sp': split, 'dv': dataset_version, 'd': decoding})[:12]}"
    return EvaluationResult(
        eval_id=eval_id,
        subject_id=subject_id,
        split=split,
        dataset_version=dataset_version,
        scorer="normalized_exact_match_v1",
        num_correct=num_correct,
        num_total=total,
        accuracy=round(num_correct / total, 6),
        retrieval_enabled=False,
        source_context_provided=False,
        decoding=decoding,
        predictions=tuple(predictions),
        elapsed_seconds=elapsed,
        metadata=meta,
    )
