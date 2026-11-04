# Hierarchical and Deadline-Aware RAG

Internship project at UniME, supervised by Francesco La Rosa.

## Current stage

MedQuAD preparation. The prepared sample contains 3,000 QA pairs from
`3_GHR_QA`, selected with random seed 42, and is stored in
`data/processed/ghr_3000_qa.jsonl`.

The next stages are a retrieval benchmark and a BM25 baseline. These
experiments have not been performed yet.

## Requirements and scripts

The existing scripts use Python 3 and its standard library; no third-party
packages are required. Run commands from the project root.

Audit the existing processed sample:

```sh
python scripts/check_dataset.py
```

With the original MedQuAD dataset available locally at `data/MedQuAD/`,
inspect the source dataset:

```sh
python scripts/inspect_medquad.py
```

To regenerate the processed sample from `data/MedQuAD/3_GHR_QA/` (overwrites
the existing JSONL file):

```sh
python scripts/prepare_dataset.py
```

The original MedQuAD copy, virtual environments, secrets, caches, and logs
are excluded from version control.
