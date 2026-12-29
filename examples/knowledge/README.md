# Depot bulletins v1

This local smoke dataset contains nine fictional depot bulletins with two short-answer questions per bulletin. The passages and questions were authored for Shift. Each depot has its own pair of facts. The dataset is distributed under the [MIT License](LICENSE), including permission for commercial use and redistribution subject to retaining its notice.

## Episodes and access

Each line of a contexts file contains a depot's stable `source_id`, `title` and `text`. Each line of a QA file contains a question `id`, its `source_id`, the `question` and its reference `answer`. The version fixes the source split before adaptation. A depot and all its questions occur in exactly one partition. Use explicit input paths for each stage. Loading this whole directory as a training corpus would expose answer keys.

| Partition | Bulletins | Questions | Allowed use |
| --- | ---: | ---: | --- |
| train | 3 | 6 | Develop proposals from contexts/train.jsonl. qa/train.jsonl supports development checks. |
| reward | 3 | 6 | Adapt to each reward bulletin, then use its QA score for candidate ranking and policy selection. |
| final | 3 | 6 | After freezing the protocol and policy, adapt once per unseen bulletin under the frozen configuration and measure closed-book recall. |

For each evaluation episode, start from the same frozen parent checkpoint. Give the adaptation worker only the selected bulletin. Store its adapted weights separately. The scorer reads the appropriate QA file, sends one question at a time to the model, and scores the generated continuation locally. Keep QA files outside proposal generation, optimizer inputs, retrieval stores and model-visible logs. Compare with the parent on identical questions. Give both models the same short-answer prompt without the bulletin, answer, retrieval or cross-question history. The fact being tested is present in the adaptation passage by design.

Use exact match after stripping surrounding whitespace, collapsing internal whitespace, and case folding, with one point per question. Report correct answers over the total for each partition. Predeclare decoding settings and record the split hashes. Limit final scoring to the frozen run. A rerun after inspecting errors is development evidence and requires new untouched sources for a fresh final result. Because this fixture is public, isolation must be enforced by the runner. Six final questions support a smoke check with coarse score increments.

## Version check

Hash each file's UTF-8 text with line endings canonicalized to LF and exactly one terminal LF. The following SHA-256 pins define v1.

| File | SHA-256 |
| --- | --- |
| contexts/train.jsonl | `7ea0a6df32f5f212727378097add77fa2364517f41dbb137b21f6553f3248551` |
| qa/train.jsonl | `b01062726a810e30cf3a1177e66098fb3494c1eab53d50ce251ce3ef24f3bfd2` |
| contexts/reward.jsonl | `6c3a7ff0120e664b3497a1b2fa83f6ea0f88d025aa68c08c64405c93620da007` |
| qa/reward.jsonl | `52b8805ebed755f83d2108ea53ae67991ce9dd564f26084723a58a6ad852ab19` |
| contexts/final.jsonl | `76de2b4318a1396d485fe189c155a2c6da6b9c008d247e43ca7eb388b0e21457` |
| qa/final.jsonl | `adb3d54988b304ed693994b19967c96299fa27471951a4d1f38624f8f25bed4b` |

Run from the repository root using Python 3.12.

```python
import hashlib
from pathlib import Path

for path in sorted(Path("examples/knowledge").glob("*/*.jsonl")):
    text = path.read_text(encoding="utf-8").rstrip("\n") + "\n"
    print(path, hashlib.sha256(text.encode("utf-8")).hexdigest())
```
