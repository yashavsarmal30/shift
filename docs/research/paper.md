# SEAL paper inventory

Adam Zweiger, Jyothish Pari, Han Guo, Ekin Akyürek, Yoon Kim, and Pulkit Agrawal. *Self-Adapting Language Models*, arXiv:2506.10943v2, 18 September 2025. Retrieved 29 December 2026. The versioned PDF is 25 pages and 2,648,670 bytes, SHA-256 `5864d17cd518e9c4bc981862060715db79092e29b7eff943f902e1868d0c3413`. [Paper history](https://arxiv.org/abs/2506.10943) · [Versioned PDF](https://arxiv.org/pdf/2506.10943v2) · [Full text including appendices](https://arxiv.org/html/2506.10943v2)

## Reading the experiments

Algorithm 1 conditions edit generation on a context. Each trial starts from the current model, trains on the edit and scores the adapted model on a separate target. ReST-EM then fits the editing policy to selected generations. Reward depends on the starting weights, so the authors resample after updating the policy. Equations 3–4 treat the reward as fixed during that update. [Section 3.1](https://arxiv.org/html/2506.10943v2#S3.SS1)

| Domain | Training and evaluation unit | Interpretation |
|---|---|---|
| Knowledge incorporation | Qwen2.5-7B, SQuAD v1.1. Per round, rank five passage edits by mean downstream QA accuracy over three adaptation seeds. Fit the best per passage across 50 passages. Repeat for two rounds. | Single-passage evaluation uses LoRA, omits the passage at inference, and uses GPT-4.1 grading. The multi-passage experiment aggregates edits and fully fine-tunes. [Appendix B](https://arxiv.org/html/2506.10943v2#A2) |
| Few-shot adaptation | Llama-3.2-1B-Instruct, 11 filtered ARC training tasks. The policy chooses transformations, loss mask, learning rate and epochs. Keep correct, budget-compliant configurations from 15 trials per task. | Table 1 counts successful edits across five samples for each of eight selected evaluation tasks. Selection favored tasks solvable with oracle test-time training. [Appendix A](https://arxiv.org/html/2506.10943v2#A1) |

## Limits of transfer

Sequential evaluation reveals declining retention. Inner training and scoring dominate cost and require labeled evaluation targets. Appendix B separately examines scaling, alternative methods, proxy rewards and prompt choice. Improving retention or learning from self-generated evaluation questions remains future work. [Limitations](https://arxiv.org/html/2506.10943v2#S5) · [Discussion](https://arxiv.org/html/2506.10943v2#S6)

Use the research mapping for the corresponding reference code. All experimental observations here are the authors’ findings. Shift evaluation requires independent local evidence.
