# Blockers

`P05-T03` cleared on 2026-12-29. In Phase 08 (`0.2.0`), `P08-T01`, `P08-T02`, `P08-T04`, and `P08-T05` passed all local CPU, integration, security, E2E, and live PostgreSQL 16 verification gates, and `pip-audit` now reports **0 known vulnerabilities across all extras including `--extra train`** (`transformers==5.27.1`, `accelerate==1.16.0`, `peft==0.22.0`, `safetensors==0.8.0`).

## Open hardware blocker

1. **`P08-T03` — CUDA/BF16/QLoRA real-hardware execution (`BLOCKED` on CPU-only host)**: Host has NVIDIA MX350 (2 GiB VRAM) and `torch==2.7.1+cpu` (no CUDA runtime). Code unlocks CUDA/BF16/FP16/QLoRA (`bitsandbytes`), batched padded collation (`batch_size=2` CPU verified), gradient checkpointing, multi-metric eval, and zero-CVE ML dependencies, while honestly rejecting `device="cuda"` / `use_qlora=True` when CUDA is unavailable (zero simulated CUDA success).

## Remaining environment limitations (disclosed openly)

1. **Full-scale SEAL GPU reproductions**: Qwen2.5-7B SQuAD and Llama-3.2-1B-Instruct ARC reproductions require A100/H100-class GPUs and remain unrun.
2. **Hosted GitHub Actions**: `.github/workflows/ci.yml` matches all verified local commands, but remote GitHub Actions execution has not occurred on this local-only checkout.
3. **Asymmetric OIDC JWKS**: HS256 JWT validation is built-in (stdlib); asymmetric RS256/ES256 verification explicitly rejects tokens unless an external JWKS/PyJWT verifier is configured.
4. **Initial git commit/tag**: Repository has no commits yet; commit/tag only when requested/authorized by the user.
