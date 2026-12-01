# Project 2 results snapshot

These are analytical RAPID-LLM predictions, not measured GPU results. Reproduce with
`python reproduce.py` after the root README setup. Fresh results are written to
`output/project2_required/`; this folder is a reviewable snapshot of completed runs.

- `required_comparison.png` / `.pdf`: batch-16 results and maximum fitting batches.
  Source: `required_results.csv` and `maximum_batches.csv`.
- `prompt_length.png` / `.pdf`: batch-4 prompt-length sweep at window 1024.
  Source: `case_studies.csv`.
- `window_size.png` / `.pdf`: batch-4 window sweep at prompt 8192.
  Source: `case_studies.csv`.

All case-study configurations fit the modeled memory. Required dense batch-16 runs
exceed capacity, so their timing is hypothetical. No model accuracy measurements
are available; see `../../PROJECT2.md` for assumptions and interpretation.

- `published_validation.csv`: Mistral 7B published cache-capacity comparison;
  generated through RAPID-LLM's memory estimator. Paper and model both give an
  8x retained-KV reduction at 32K context / 4K window. This is not GPU latency
  validation. See `../../PROJECT2.md` for the source, scope and reproduction command.

- `logits_comparison.csv` and `.png/.pdf`: controlled batch-16 comparison of
  inherited full-prompt and optional last-token-only prefill logits.
- `logits_maximum_batches.csv`: verified last-token-only capacity boundaries.
- `logits_all_runs.csv`: runs used for that comparison and capacity search.
  Reproduce with `python reproduce.py --suite logits` (also included in the default
  one-shot script). See PROJECT2.md for assumptions and the default-policy limits.
