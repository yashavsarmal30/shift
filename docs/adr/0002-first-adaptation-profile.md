# 0002 — First local adaptation experiment

Accepted design for P00-T03, 2026-12-29. Execution evidence starts with the Phase 01 model-provider gate.

## Inputs and ownership

Use SmolLM2-135M-Instruct and its tokenizer at the same revision in the [model profile](../research/model-profile.md). Load standard architecture classes and safetensors from a local snapshot. Any initial download is a separate, explicit setup operation. Distribute independently written platform code under [MIT](../../LICENSE-SHIFT). Keep model weights outside the package. The [source inventory](../research/source-inventory.md) identifies inherited material and the [third-party notices](../../THIRD_PARTY_NOTICES.md) track its licensing.

Use the [fictional knowledge dataset](../../examples/knowledge/README.md) with fixed source groups and separate questions. Both the model scale and the dataset differ from the original SEAL experiments. The goal of this profile is to measure whether an isolated update persists on this host.

## Worker and evaluation design

The local application owns dataset manifests, jobs and immutable artifact references. A separate worker receives a versioned context and a bounded training request. Validate generated examples before tokenization. Load one designated base, freeze it, and train a fresh adapter for each trial. Save the adapter, parent revision, configuration and measurements. Reload the saved adapter before scoring. Human approval is a separate operation after evaluation.

Start with CPU FP32, one job, at most four CPU threads, batch size one, sequence length 256, at most two candidate edits and eight optimizer steps per candidate. Use rank-four LoRA on query and value projections, AdamW at 0.0003, seed 42 and a 10-minute wall-clock budget per trial. Record actual memory and elapsed time. If these limits prevent a real optimizer step or reload, record the failure. GPU profiles remain unvalidated.

Evaluate the untouched base and reloaded candidate with identical questions, greedy decoding and at most 24 generated tokens. Supply only the question at inference. Score whole answers with normalized exact match (case-fold, trim, collapse whitespace) and report the numerator and denominator. Use the reward partition for candidate selection. Freeze the edit policy, budget and scorer before opening the final partition. For final episodes allow adaptation only on the episode's unlabeled context. Keep question/answer files out of the proposal and training interfaces.

The eventual outer loop samples edits, runs each trial from the same parent, selects by downstream reward, and fits the editing policy to selected edits. Adapter persistence, reward gains and editing-policy improvement require separate tests. See the [paper-to-code mapping](../../instructions/docs/research/research-mapping.md) for the published algorithms and scope of the planned extensions. The initial sample supports an integration check. A broader performance claim requires a larger independent evaluation.
