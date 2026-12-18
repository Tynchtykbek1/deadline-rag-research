# Results of the laptop runs of 18 December 2026

Small summary files of the runs described in `docs/technical_report.md` (Sections 5 and 6). They were
produced on the student's laptop (Intel i5-8265U, 8 logical CPUs, AC power, Windows, Ollama 0.40.14, CPU only)
and copied here without changes, except the two files marked below. The large raw files (`answers.jsonl`
with full evidence, run logs, per-trial server records) stay on the laptop.

| Folder | Run | Files |
|---|---|---|
| `isolated_cold_qwen15b/` | `scripts/isolated_deadlines.py --model qwen2.5:1.5b`, 12 cold trials (3 dev queries x 1/3/5/10 s). A first attempt overlapped with an Ollama shutdown and is not used. | `summary.csv` |
| `fast_answers_qwen3_4b/` | `scripts/fast_answers.py --model qwen3:4b --queries 20 --conditions fast` | `summary.csv`, `protocol.json` |
| `answer_eval_20/` | `scripts/fast_answers.py --queries 40 --conditions fast` with `qwen2.5-coder:3b`, then 20 selected completed answers scored and compared with the local judge (`scripts/judge_agreement.py`) | `summary.csv` (all 40 queries), `selection.json`, `claude_scores.csv`, `judge_scores.csv`, `agreement_qwen2.5-coder_3b_claude_labels.json` |

Notes:
- `claude_scores.csv` holds the correctness and faithfulness scores (0-2) assigned by an AI assistant (Claude)
  with the reason for each answer. It is a compact version of the laptop's `claude_labels.csv` (which also repeats
  question, answer and reference text).
- `judge_scores.csv` is a compact version of the laptop's `judge_qwen2.5-coder_3b.jsonl` (scores and seconds only;
  the judge's written explanations are left out). The local judge sometimes wrote explanations that describe
  content of the reference that the answer did not contain.
- Line endings and the BOM of the laptop CSV files may differ.
