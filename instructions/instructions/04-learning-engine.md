# Learning engine specifications

## Interfaces
Define versioned typed contracts for TaskContext, SelfEditProposal, TrainingExample, TrainingConfig, CandidateArtifact, EvaluationResult, RewardResult and PolicyVersion. Record schema version, IDs, provenance and config. Exact field names are engineering decisions, document them and test compatibility.

## Candidate generation and training
A compatible model proposes structured edits (training examples/transforms, learning objective, allowed hyperparameters/LoRA, masking, sample selection and augmentation). Validate schemas and allowlists, bounds, budget, authorization and source evidence independently. Deduplicate, rank, retry bounded invalid candidates; reject free-form execution.
Use PyTorch/Transformers/PEFT or verified equivalents. Real SFT with LoRA first; QLoRA/mixed precision/selective layers/full parameters only when supported and tested. Record tokenizer/base revision, optimizer, seed, precision, gradient accumulation/clipping, checkpoint, compute. Immutable base; isolated candidate/adapters, checkpoint/resume/cancel. Do not export full model weights unnecessarily. Verify optimizer step, parameter changes, reload from disk and inference without source/RAG. For each candidate start from the same designated parent artifact for fair comparison.

## Outer loop
Verify exact published algorithm before implementation. Concept: sample candidate edits from versioned policy, adapt isolated copies, score downstream held-out task, select high-reward trajectories, update editing policy using the documented ReST-EM-style selective SFT, then iterate with new policy versions. Track policy separately from candidate artifacts even when they share base model. Inner training updates task model; outer learning updates edit-generation behavior. Test actual policy changes and selection/reward logging across more than one cycle; ordinary SFT is not the outer loop.
Reward config must define normalized metrics, weights and mandatory gates. Consider acquisition vs baseline, prior retention, generalization, safety and measured time/compute; a reward cannot override safety or permission failure. Keep reward validation separate from final test data.
## Profiles
Support local small-model genuine CPU smoke where feasible; optional consumer GPU and enterprise/distributed configurations only when tested or marked unvalidated. Estimate compute, use explicit candidate/step/work limits, detect hardware. No silent fallback to mock. Inference-only APIs cannot train hosted weights; remote generation/evaluation opt-in, no secrets/data by default.

## Phase 08 extensions (serving-time TTT and modular adapters)
- **Warm multi-LoRA serving & GPU profile**: Keep frozen base weights resident in memory with SHA-256-verified LRU adapter hot-swapping (or vLLM multi-LoRA) rather than reloading weights per request. Unlock CUDA/BF16/QLoRA (`bitsandbytes`) and batched padded collation only when validated on target hardware.
- **Modular domain adapters**: Support multiple domain/skill LoRAs routed or composed cleanly over one shared base model (`self-edit-part1` modular subroutine pattern adapted to PEFT). Reject unconstrained architectural rewriting or differentiable topology morphing on standard pretrained checkpoints.
- **Two-tier live session LoRA TTT**: Live serving customization may update *only* an isolated, TTL-bounded ephemeral session LoRA adapter subject to `ProposalBudget`, PII/injection filtering, and instant fallback to the approved base/RAG path. Session adapters never mutate shared production weights and must graduate through held-out evaluation and human approval before promotion.
