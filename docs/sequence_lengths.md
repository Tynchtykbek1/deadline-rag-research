# Sequence-length verification

Verified against the installed sentence-transformers **5.7.0**, transformers
**5.20.2**, torch **2.14.1+cpu** and Hugging Face Hub **2.4.0**.
Evidence: `results/smoke_truncation_checked/preflight_checks.json`.

## Measurement versus inference

The warnings `641 > 256` and `639 > 512` originate in the corpus-length audit:
it explicitly calls the tokenizer with `truncation=False` to measure complete
documents. Those untruncated IDs are counted, not passed into a model. The
warnings remain visible; no warning filters or logger suppression were added.
The CLI prints which length-measurement phase is running.

Installed `sentence_transformers/base/modules/transformer.py` uses
`padding=True, truncation="longest_first"` in `preprocess`. The effective limits
are 256 for dense and 512 for the cross-encoder's complete query-document pair,
including special tokens. The cross limit is bounded by tokenizer maximum,
architecture position limit and `max_seq_length`.

Real model execution was checked on the longest corpus document
`d_0c339883bdffa901ca1619790129fe1f6f118f696d0fcdd043cb6c19cf20afba`:

| Pipeline | Complete input tokens | Actual inference tokens |
|---|---:|---:|
| Dense document encoding | 1000 | 256 |
| Cross-encoder, query “What is this condition?” plus document | 1006 | 512 |

An assertion also guards the actual token-embedding inputs throughout indexing
(if uncached), probes, warmup and online inference. It fails on any over-limit
tensor. The embedding layer is used because ST 5.7 calls the HF model's `forward`
directly, bypassing hooks on that model's `__call__`; its embedding layer is still
called normally. An initial diagnostic using the outer hook observed no calls
and was corrected before the full run. Probe inputs and guard statistics are
recorded in `experiment.json`. Probes and raw-length audits are outside query
timing; the lightweight forward guard is included in online timing.

## Supported API replacements and offline loading

- `SentenceTransformer.get_sentence_embedding_dimension()` →
  `get_embedding_dimension()`; the installed source explicitly marks the former
  as deprecated. Cache validation still checks the returned output dimension.
- `CrossEncoder.max_length` → `max_seq_length`, including reads and writes.
  The installed deprecated property's getter/setter delegate to the new property.
- Minimum sentence-transformers version is now 5.7, matching the verified API.
- Cached loading uses pinned commit IDs and `local_files_only=True`, without
  `HfApi.model_info`. Hub 2.x checks snapshot completeness; offline lookup uses
  the same exclusions for unneeded ONNX/OpenVINO/alternate-format weights as the
  original download. Both requested PyTorch models loaded successfully offline.

All four methods' 3-query rankings, scores and metrics matched the user's
`results/smoke_restored` exactly after these changes (maximum score difference 0).
The original smoke and all prior artifacts were preserved.
