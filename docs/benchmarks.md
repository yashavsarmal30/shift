# Local CPU benchmark results

Recorded 2026-12-29 on Windows 11 x64 (`Intel Core i5-1135G7`, 16 GiB RAM, Python 3.12.14, `torch==2.7.1+cpu`, `transformers==4.52.4`, `peft==0.15.2`). All runs used `HuggingFaceTB/SmolLM2-135M-Instruct` commit `12fd25f77366fa6b3b4b768ec3050bf629380bac` (SHA-256 `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`) and `examples/knowledge/` (`depot-bulletins-v1-e6103d39db6b259e`).

> **Scope warning**: These are Shift small-CPU verification measurements. They are **not** reproductions of the SEAL paper's Qwen2.5-7B / Llama-3.2-1B-Instruct GPU experiments. Original paper metrics live separately in [paper.md](research/paper.md).

## Frozen `final` split comparison (P07-T02)

Source artifact: [baseline_comparison_final.json](../artifacts/evidence/P07/baseline_comparison_final.json). Evaluated once under the predeclared ADR 0002 scorer (`normalized_exact_match_v1`, greedy, `max_new_tokens=24`, `seed=42`).

| Method | Retrieval / context | Trainable params / steps | Loss (start → end) | L2 delta | Exact match | Note |
| --- | --- | --- | --- | ---: | ---: | --- |
| Base closed-book | None / none | 0 / 0 | — | 0 | `0/6` (0.0%) | Baseline unfamiliar with fictional depots |
| Lexical RAG (`top_k=1`) | Yes / yes | 0 / 0 | — | 0 | `0/6` (0.0%) | Qualitative observation: 4/6 answers contained the gold substring inside a full sentence (`"coral bin"`, `"On Monday"`, `"finch"`, `"drawer 57"`) |
| Raw-passage SFT LoRA | None / none | 230,400 / 6 (`lr=5e-4`) | `5.8237 -> 4.9513` | `0.7457` | `0/6` (0.0%) | 943,050 B adapter, `4.34s`, peak RSS `1.11 GiB` |
| Self-edit LoRA (`d07` only) | None / none | 230,400 / 4 (`lr=3e-4`) | `4.6163 -> 3.5434` | `0.3589` | `0/2` (0.0%) | 1/1 valid model-generated JSON proposal, 0 failures, 943,050 B adapter |

## Additional measured runs

- **P01-T04/T05 inner episode (`train`, `d01`)**: 2 real self-edit proposals trained (`230,400` params, 4 steps each, `2.80s` and `2.72s`, `l2_delta=0.3603` / `0.3520`), reloaded cleanly, `0/2 -> 0/2` closed-book exact match ([inner_episode_d01.json](../artifacts/evidence/P01-T04-T05/inner_episode_d01.json)).
- **P02-T02 two-cycle ReST-EM policy (`reward`, `d04`)**: `policy-r1-08bbebee65` (`loss 0.4684 -> 0.4528`, `l2_delta=0.2147`, `5.39s`) reloaded to generate Round 2 proposals, then `policy-r2-bc4f764565` (`loss 0.4714 -> 0.4561`, `l2_delta=0.2147`, `5.09s`) ([phase02_verify.json](../artifacts/evidence/P02/phase02_verify.json)).
- **P02-T03 few-shot synthetic grid (`grid-flip-h-1`)**: `l2_delta=0.3747`, loss `2.1367 -> 2.3408`, exact match `False`.
- **P03 sequential (`train`, `d01 -> d02`)**: `no_replay` vs `with_replay` (`replay-241f6e67e0ff`, cycle-2 loss `5.3331 -> 4.4842` vs `5.3331 -> 5.0418`), closed-book exact match remained `0.0` so `average_retention=null` ([sequential_verify.json](../artifacts/evidence/P03/sequential_verify.json)).

## Honest findings

1. Real LoRA gradient updates, frozen base immutability, adapter persistence, disk reload, and outer-policy updates all execute cleanly on CPU in seconds per trial (~1.1–1.2 GiB peak RSS).
2. Under the tiny 4–6 step CPU smoke budget and strict whole-answer exact-match scoring, neither SFT nor self-edit moved `SmolLM2-135M-Instruct` off `0%` exact match (and even lexical RAG scored `0/6` exact match despite placing the right answer inside 4/6 full-sentence outputs). Measuring genuine closed-book accuracy gains requires a stronger base model / longer training budget / separate semantic or substring evaluation metric declared on a **fresh** dataset split.

## 24-step development probe (`train` split `d01` — separate from frozen `final`)

Source artifact: [dev_24step_probe.json](../artifacts/evidence/P07/dev_24step_probe.json). Rank-8 LoRA (`460,800` trainable params, `lr=5e-4`, `seed=42`, zero context and zero retrieval at inference):

| Variant | Loss (start → end) | L2 delta | Elapsed | Exact match |
| --- | --- | ---: | ---: | ---: |
| `raw_passage_24step` (passage text only) | `4.6219 -> 1.5548` | `6.2639` | `19.03s` | `0/2` (0.0%) |
| `oracle_train_qa_upper_bound_24step` (`train` QA pairs) | `5.5742 -> 0.0413` | `4.4517` | `14.87s` | **`1/2` (50.0%)** (`d01-q2`: `"Tuesday"` exact match) |

This development upper bound confirms the LoRA training → disk save → reload → closed-book inference pipeline genuinely encodes and recalls a fictional fact in adapter weights on CPU, and illustrates why QA-formatted self-edits outperform raw-passage memorization. Frozen `final`-split numbers above remain untouched.

## Real-world benchmark suite (`benchmarks/run_real_world_suite.py`)

Source artifact: [real_world_comparison.json](../artifacts/evidence/benchmarks/real_world_comparison.json) (`267.44s`, `SmolLM2-135M-Instruct` CPU FP32, rank-8 LoRA, `lr=5e-4`, `seed=42`, `max_steps=15`, `qa_upper_steps=25`, greedy `max_new_tokens=24`).

### SQuAD v1.1 real Wikipedia slice (5 articles, 21 questions, CC-BY-SA-4.0)

Articles from `general-knowledge/data/squad_val.json`: `Normans`, `Martin Luther`, `Amazon rainforest`, `Pharmacy`, `Kenya`.

| Method | Mode | Exact Match | SQuAD F1 | Contains Gold |
| --- | --- | ---: | ---: | ---: |
| Base (closed-book) | closed-book | `0/21` (0.0%) | `0.015` | `0/21` (0.0%) |
| Lexical RAG (top-1) | retrieval ON | `0/21` (0.0%) | **`0.045`** | **`3/21` (14.3%)** |
| Raw-Passage SFT LoRA | closed-book | `0/21` (0.0%) | `0.022` | `0/21` (0.0%) |
| Self-Edit LoRA (model QA) | closed-book | `0/21` (0.0%) | `0.014` | `0/21` (0.0%) |
| QA-SFT LoRA (upper bound) | closed-book | `0/21` (0.0%) | `0.014` | `0/21` (0.0%) |

### Depot Bulletins v1 (`reward` split, 3 bulletins, 6 questions, MIT)

| Method | Mode | Exact Match | SQuAD F1 | Contains Gold | Notable Hits |
| --- | --- | ---: | ---: | ---: | --- |
| Base (closed-book) | closed-book | `0/6` (0.0%) | `0.000` | `0/6` (0.0%) | — |
| Lexical RAG (top-1) | retrieval ON | `0/6` (0.0%) | `0.222` | **`2/6` (33.3%)** | `"The otter seal"`, `"drawer 41"` |
| Raw-Passage SFT LoRA | closed-book | `0/6` (0.0%) | `0.000` | `0/6` (0.0%) | — |
| **Self-Edit LoRA (model QA)** | closed-book | **`1/6` (16.7%)** | `0.167` | `1/6` (16.7%) | `d04-q2`: `"Thursday"` (exact, zero context) |
| QA-SFT LoRA (upper bound) | closed-book | **`2/6` (33.3%)** | **`0.333`** | **`2/6` (33.3%)** | `d04-q2`: `"Thursday"`, `d05-q1`: `"otter"` |

### Upstream SEAL reference (from `general-knowledge/results/query_server/eval/*.json`, Qwen2.5-7B A100/H100 — NOT run locally)

- `base`: `0.3267 → 0.3968` (`+0.0701`), `naive`: `0.3231 → 0.3351` (`+0.0120`), `iter1`: `0.3329 → 0.4268` (`+0.0939`), `iter2`: `0.3336 → 0.4699` (`+0.1363`), `gpt4_1`: `0.3177 → 0.4631` (`+0.1455`) (`n_articles=200`, `r=32, alpha=64, epochs=10, lr=0.001`).

Both sets of numbers are served live in the redesigned dashboard's **Benchmarks** tab (`/api/v1/benchmarks` and `/api/v1/benchmarks/upstream-reference`).
