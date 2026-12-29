# Initial CPU adaptation profile

## Model and tokenizer revision

The selected English instruction model is HuggingFaceTB/SmolLM2-135M-Instruct, commit `12fd25f77366fa6b3b4b768ec3050bf629380bac`. Use that revision for both tokenizer and weights. The model card explicitly declares Apache-2.0 for the release. The pinned tree includes the tokenizer files with no separate license declaration. For local commercial use and adaptation the repository license permits use and derivative works. If redistributing model material, include Apache-2.0, preserve applicable attributions and NOTICE material, and identify changes. Reference the published model separately from the Shift source distribution. [Model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/README.md) · [Apache License §§2–4](https://www.apache.org/licenses/LICENSE-2.0)

The Hub manifest reports 134,515,008 BF16 parameters. The model configuration uses `LlamaForCausalLM` with 30 layers, hidden width 576, nine attention heads, three key/value heads, and 8,192 position embeddings. The tokenizer configuration includes a GPT2Tokenizer class, a chat template, and an 8,192-token model maximum. The end-of-turn token also serves as the padding token. Use the tokenizer attention mask to exclude padding from the loss while preserving genuine end-of-turn labels. [Configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/config.json) · [Tokenizer configuration](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer_config.json)

| Artifact in pinned revision | Published size (bytes) |
|---|---:|
| model.safetensors | 269,060,552 |
| config.json | 861 |
| generation_config.json | 132 |
| tokenizer.json | 2,104,556 |
| tokenizer_config.json | 3,764 |
| special_tokens_map.json | 655 |
| merges.txt | 466,391 |
| vocab.json | 800,662 |

The published SHA-256 for the weights is `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`. These are remote metadata checks. Verification of downloaded bytes, model loading, generation and optimizer state belongs to the subsequent implementation gates. [Pinned Hub manifest](https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct/revision/12fd25f77366fa6b3b4b768ec3050bf629380bac?blobs=true)

## Candidate training environment

These exact releases have published Python 3.12-compatible wheel tags for the Windows x64 target. The versions are candidates for the optional training environment. Availability of the artifacts was verified through each release's PyPI JSON. Installation, binary compatibility, transitive dependency resolution and runtime behavior require testing with the eventual lockfile.

| Component | Version | Main license and versioned source |
|---|---|---|
| torch | 2.7.1 | [BSD-3-Clause and bundled component terms](https://github.com/pytorch/pytorch/blob/v2.7.1/LICENSE) |
| transformers | 4.52.4 | [Apache-2.0](https://github.com/huggingface/transformers/blob/v4.52.4/LICENSE) |
| peft | 0.15.2 | [Apache-2.0](https://github.com/huggingface/peft/blob/v0.15.2/LICENSE) |
| accelerate | 1.7.0 | [Apache-2.0](https://github.com/huggingface/accelerate/blob/v1.7.0/LICENSE) |
| safetensors | 0.5.3 | [Apache-2.0](https://github.com/huggingface/safetensors/blob/v0.5.3/LICENSE) |

These main licenses permit use with separately licensed Shift code, including commercial use. Distributing a wheel bundle or container requires preserving the notices and terms of its actual contents, including third-party components in binary wheels. The initial plan distributes project source and references the model by revision.

## Bounded smoke run

Run one CPU candidate at a time with at most four CPU threads, batch size 1, a first-run sequence length of 128 tokens, four optimizer steps, and a fixed seed of 42. The [experiment budget](../adr/0002-first-adaptation-profile.md) permits up to 256 tokens and eight steps per candidate, two candidates, and ten minutes per trial. Use float32 arithmetic, vanilla AdamW at 0.0003, and train only rank-4 LoRA adapters (alpha 8, dropout 0) on query and value projections. Begin with a locally cached safetensors model, disabled remote code and no external grading. Use a separate adapter directory per trial. Record elapsed time and observed memory at execution. A float32 copy of the parameter values alone needs 538,060,032 bytes. Runtime, activations, allocator overhead and library loading increase peak usage. The host inventory reported roughly 1.8 GiB free RAM at the time of observation. Recheck available memory before starting the bounded trial. [Host inventory](../environment.md)

This small model and CPU budget form a Shift smoke profile. Record trainable parameter count, actual steps, adapter tensor differences and a clean reload before reporting a successful update. Evaluate no-context QA and report the observed downstream change, including zero or negative changes. The original SEAL experiment and its target scales are documented separately. [SEAL source inventory](source-inventory.md)
