# Third-party notices

The independent Shift platform code under `src/shift/` is distributed under the MIT license in [LICENSE-SHIFT](LICENSE-SHIFT).

## SEAL research software

The inherited `few-shot/` and `general-knowledge/` research pipelines and their supporting scripts derive from SEAL. The upstream MIT notice credits **Copyright (c) 2025 Adam Zweiger**. Include the complete notice when distributing copies or substantial portions of the covered software. The inventory lists the pinned revision, locally changed files and additional assets. [License text](LICENSE) · [Source inventory](docs/research/source-inventory.md)

SEAL's few-shot documentation credits Ekin Akyürek's `marc` project. Its MIT notice credits **Copyright (c) 2024 Ekin Akyürek**. The permission notice and warranty disclaimer are the MIT text reproduced in [LICENSE](LICENSE). Retain both this attribution and that text with copies containing the derived material. The linked revision establishes the license observed in the source project. SEAL's README identifies no precise revision for its original import. [SEAL acknowledgement](https://github.com/Continual-Intelligence/SEAL/blob/6d9c9f9ee392c6cc618e771f399d436d190f6ca4/few-shot/README.md) · [marc license](https://github.com/ekinakyurek/marc/blob/95b334872d435d5639135b32039577e2853a706b/LICENSE)

Credit the original authors when describing the SEAL algorithm. The paper inventory identifies the reviewed publication and the citation file provides its bibliographic details. [Paper inventory](docs/research/paper.md) · [Citation metadata](CITATION.cff)

## Datasets, models and experiments

Third-party datasets, bundled research outputs, images, weights and tokenizers have separate provenance and terms. The root software licenses establish permissions for the covered code. Check the source and terms of each asset before redistributing the inherited research tree. Release clearance for the inherited datasets, generated records, and images remains unverified.

The Shift example dataset has its own terms in the example directory. Record the source revision and model-specific terms whenever selecting external weights. Packages named in the research requirements and the platform lockfile retain their own licenses. [Local dataset](examples/knowledge/) · [Platform lockfile](uv.lock) · [Research dependencies](requirements.txt)
