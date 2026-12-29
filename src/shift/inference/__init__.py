"""Model providers, hardware inventory, and closed-book baseline inference."""

from .provider import (
    DEFAULT_MODEL_COMMIT,
    DEFAULT_MODEL_ID,
    DEFAULT_SAFETENSORS_SHA256,
    HardwareInventory,
    InferenceOnlyProvider,
    LocalCausalLMProvider,
    ModelCapability,
    ModelProvider,
    ProviderError,
    UnsupportedTrainingError,
    compute_file_sha256,
    download_pinned_snapshot,
    evaluate_closed_book,
    format_qa_prompt,
    probe_hardware,
    read_process_rss_bytes,
    resolve_torch_device_and_dtype,
)
from .serving import CacheStats, WarmMultiLoRACache
from .vllm_adapter import VLLMMultiLoRAProvider

__all__ = [
    "CacheStats",
    "DEFAULT_MODEL_COMMIT",
    "DEFAULT_MODEL_ID",
    "DEFAULT_SAFETENSORS_SHA256",
    "HardwareInventory",
    "InferenceOnlyProvider",
    "LocalCausalLMProvider",
    "ModelCapability",
    "ModelProvider",
    "ProviderError",
    "UnsupportedTrainingError",
    "VLLMMultiLoRAProvider",
    "WarmMultiLoRACache",
    "compute_file_sha256",
    "download_pinned_snapshot",
    "evaluate_closed_book",
    "format_qa_prompt",
    "probe_hardware",
    "read_process_rss_bytes",
    "resolve_torch_device_and_dtype",
]
