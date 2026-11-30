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
