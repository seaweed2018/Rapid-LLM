# Project 2: sliding-window attention

Core implementation and required evaluations are complete. Use Python 3.12 and the course README setup instructions.

The model's existing `attention.window` block selects the window and layer pattern.
Window size includes the current token. Every sixth layer is global, giving 29 local
and 5 global layers for the supplied 34-layer Gemma configuration. A missing window
block preserves the original attention behavior.

- Decode prices local attention at `min(context, window)`; projections and FFNs keep
  their original dimensions. H4 applies the appropriate timing to each layer only
  when local layers are present.
- Prefill counts FlashAttention tiles intersecting the causal sliding band. Boundary
  tiles are charged in full, consistent with the original dense tiled model. All
  prompt tokens still pass through projections and FFNs.
- H3 provides per-layer KV-cache capacity, capped only for local layers.
  KV-cache fetch accounting follows the original dense trapezoidal convention,
  with the context length capped at the window size for local layers.
- Decode sampling adds the window-saturation boundary when local attention is active
  and the boundary falls strictly inside the decode interval.

The implementation targets single-GPU dense inference with FlashAttention prefill.
Sliding-window attention for training, MoE, MLA and sharded local attention is not
supported. When sliding-window attention is disabled, the original Dense/MoE timing
selection is preserved. Energy estimates
remain inherited dense-template estimates and are explicitly flagged; they are not
project evaluation metrics. Prefill KV store traffic still counts all generated K/V
writes, including entries later evicted; it is distinct from retained cache capacity.

Keep the supplied hardware files unchanged. The required experiment uses batch 16,
prompt 8192 and output lengths 128 and 256. `seq_len` is prompt plus output, so use
8320 and 8448 respectively. Compare with identical model configurations without the
window block.

The original simulator models vocabulary outputs for all prompt tokens in prefill;
this can dominate peak memory. Report that assumption and capacity failures rather
than changing hardware or silently optimizing the baseline.

Validation: `python -m pytest -q` (66 passed, 2 skipped). Added checks enumerate a causal
mask independently of the tile-count implementation, verify the Gemma pattern and
saturation samples, check real per-layer memory estimates against analytical byte
counts, and verify MoE timing compatibility, decode sampling boundary conditions,
neutral window configurations and KV-cache fetch accounting. All 25 simulator runs
were reproduced with identical performance metrics. Neutral window configurations
also produce consistent KV-cache fetch statistics with the dense baseline.

Remaining submission work: final presentation assembly and uploading the latest commits to the fork.

## Reproduction

After the setup in README.md, run:

```sh
python reproduce.py
```

This runs both required output lengths (128 and 256), dense versus sliding-window,
at batch 16, then searches for the largest fitting batch separately for each case.
The search checks the memory boundary on both sides. It also runs the case studies
below and generates all three figures as PNG and PDF. Hardware stays unchanged.
Two independent simulator processes run at a time; use `--jobs 1` to run sequentially.

Outputs in `output/project2_required/`:

- `required_results.csv`: four batch-16 comparisons. `fits=false` means timing is
  hypothetical because the modeled memory capacity is exceeded.
- `maximum_batches.csv`: maximum fitting batch and measured memory at that batch
  and at the next, non-fitting batch.
- `all_runs.csv`: every run used for the comparisons and capacity searches.
- Each case subfolder: `model.yaml`, `run.log`, `result.json`, and the simulator's
  memory breakdown. `environment.txt` records Python and installed package versions.

`decode_ms_per_token` means average latency per generated token for one request
(total decode time divided by output length). Aggregate throughput additionally
multiplies by batch size. Memory units are GiB, matching this simulator's interpretation
of the supplied hardware configuration.

Successful cases are reused only when the configuration and a hash of simulator
source files match. Use `--force` to recompute everything. Fresh clones have no cache.
Use `--suite required` or `--suite studies` to run only one group; the default `all`
reproduces both. Plots for the selected suite are rebuilt from its CSV files.

### Case studies and figure mapping

All case studies use batch 4, output 128, and the same A100 configuration so both
attention designs fit and the timing comparisons do not rely on an over-capacity
baseline. Only the named variable changes in each sweep.

1. Prompt length: 512, 1024, 4096, 8192, and 16384; compare dense versus sliding
   with window 1024. The 512-token prompt plus output fits entirely within the window.
2. Window size: 256, 1024, 4096, and 16384 at prompt 8192; compare with the same
   dense baseline. Window 16384 exceeds the entire context and should match dense.

`case_studies.csv` contains all 13 distinct case-study runs. `plots/prompt_length`
and `plots/window_size` (PNG/PDF) show prefill time, decode time per token per request,
and peak memory. `plots/required_comparison` uses `required_results.csv` and
`maximum_batches.csv` for the mandated batch-16 results and capacity boundary.

These are hardware cost predictions. The simulator does not load model weights or
measure accuracy: smaller windows cannot be claimed to preserve model quality.
Weights, FFNs, projections, and the five global layers do not disappear when local
windows shrink. These unchanged costs limit total speedup and memory savings.

## Verified required results

All rows use prompt 8192, batch 16, and the unchanged A100 80 GiB configuration.
These are analytical predictions, not GPU measurements.

| Output tokens | Attention | Prefill (s) | Decode (ms/token/request) | Peak (GiB) | Fits |
|---|---|---:|---:|---:|---|
| 128 | Dense | 5.8061 | 18.2157 | 88.2425 | No |
| 128 | Sliding | 4.5776 | 11.6443 | 75.5550 | Yes |
| 256 | Dense | 5.8061 | 18.2839 | 88.2425 | No |
| 256 | Sliding | 4.5776 | 11.6543 | 75.5550 | Yes |

Dense batch-16 timing is a hypothetical compute/traffic estimate; the simulator does
not model an offloading scheme to make that configuration executable.

For both output lengths, dense fits batch 14 (78.1155 GiB) but not 15 (83.1790 GiB).
Sliding fits batch 17 (79.8255 GiB) but not 18 (84.0960 GiB). Thus maximum batch rises
from 14 to 17 (21.4%). Prefill determines the peak in these cases, explaining why
doubling the output length does not change peak memory or maximum batch.
Batch 17 has only 0.1745 GiB modeled headroom: this is a simulator capacity limit,
not a guaranteed safe deployment size including unmodeled runtime overheads.


## Case-study findings

The sweeps use batch 4 and output 128. Every run fits the modeled A100.

- At prompt 512 and window 1024, prefill, decode, and peak memory equal dense exactly:
  the context never reaches the window limit.
- At prompt 16384 and window 1024, prefill falls from 3.8659 to 2.4419 seconds
  (1.58x speedup), decode from 13.4260 to 9.9222 ms/token (1.35x), and peak memory
  from 47.7347 to 40.9378 GiB (14.2% reduction).
- At prompt 8192, reducing the window from 1024 to 256 only changes decode from
  9.6013 to 9.4269 ms/token and peak memory from 24.3089 to 23.9691 GiB. Savings
  diminish because FFNs, projections, weights, global attention, and vocabulary
  output buffers remain. This does not demonstrate that the narrower window has
  acceptable model accuracy.
- At prompt 8192 and window 16384, all three metrics equal dense exactly. This is
  both a sanity check and a regime where sliding-window attention provides no gain.

For sequence length S, the retained cache is proportional to
`29 * min(S, w) + 5 * S`, compared with `34 * S` for dense. Total memory savings are
smaller than KV savings because weights and temporary activations are unchanged.
For long prompts, local prefill attention work grows roughly as `S*w` while global
attention grows roughly as `S*S`; the five global layers still contribute quadratic
work. These statements refer to attention costs, not the entire model.

Checked-in CSV and PNG/PDF snapshots live in `results/project2_v2/`; reproduction writes
new outputs to `output/project2_required/`. Raw logs, local absolute paths, and the
Python environment are not included in the checked-in snapshots.


## Fresh-clone verification

Verified from a new local clone of commit `9e2d917`, using a new Python 3.12 virtual
environment and only the documented dependency installation. No generated output
or result cache was copied from the development checkout.

- `python -m pytest -q`: 60 passed, 2 skipped.
- `python reproduce.py`: completed all 25 simulator runs (12 required/capacity runs
  and 13 case-study runs), then generated all three figures in PNG and PDF.
- All reported numerical values in the required, maximum-batch, and case-study
  tables matched the saved snapshot within relative/absolute tolerance 1e-12.
- All three regenerated PNG figures matched the saved figures pixel-for-pixel.

Source hashes differ from older snapshots because the runner and plot code evolved;
model results were compared independently of those provenance fields. PDF files
were generated successfully; PDF byte identity is not expected because metadata
can include creation timestamps. This verification used a fresh local clone of the
committed project, not a remote download of unpublished changes.

## Published cache-capacity comparison

`python reproduce.py` now also runs `project2_validation.py` and writes
`output/project2_required/validation/published_validation.csv`, alongside the two
model configurations used. To reproduce only this comparison, run
`python project2_validation.py`. The saved table is in
`results/project2_v2/published_validation.csv`.

Source: Jiang et al., **Mistral 7B**, section 2, Table 1 and Rolling Buffer Cache,
https://arxiv.org/html/2310.06825v1#S2 (2023).
The paper reports an 8x cache-memory reduction at 32K context with a 4096-token
rolling window. We interpret 32K as 32768 tokens. For this separate validation
fixture, use Mistral's 32 all-local layers, 8 KV heads and head width 128, rather
than Gemma's hybrid layer pattern. Batch 1 and two-byte KV elements normalize the
absolute byte counts; the reduction ratio does not depend on these two choices.
The unmodified A100 configuration is used, but retained cache capacity is not
hardware dependent.

The actual RAPID-LLM MemoryEstimator returns 4.00 GiB dense KV storage and 0.50 GiB
windowed KV storage: **8.00x reduction**, matching the published ratio (0% relative
difference). The absolute GiB values are model-derived, not reported measurements
from the paper. This comparison validates the cache-capacity component against a
published analytical result. It does **not** validate measured GPU latency, total
peak memory, allocator overhead, or accuracy. The paper's separate kernel-speed
claim is not treated as an end-to-end timing target. Required Gemma experiments
and existing performance results remain unchanged.

Presentation: add a compact row to the memory-results slide (no extra slide):
'Mistral cache check, 32K / 4K: paper 8x; RAPID-LLM 8x (4.00 to 0.50 GiB).'
Say explicitly that this is cache-capacity agreement, not measured timing validation.

### Integrated reproduction verification — 2026-11-30

Ran `python reproduce.py --force` after incorporating commit `bbd22b9` and the
published cache-capacity comparison. All 25 simulator runs completed, followed by
the integrated Mistral capacity comparison and plot generation. This run used the
existing documented environment, not a new clone.

- All 4 required-result rows, 4 capacity-boundary rows, 13 case-study rows and
  2 published-validation rows matched the saved `results/project2_v2/` values.
  Numeric comparison used relative/absolute tolerance 1e-12; source/configuration
  fingerprints were excluded from value comparisons.
- All three regenerated PNG plots were pixel-identical to the saved v2 plots;
  all three PDF plots were generated successfully.
- The published retained-KV comparison produced 8x reduction, matching the paper.
- The current tests passed: 66 passed, 2 skipped (run after validation integration).

No changes to the existing presentation's performance or memory values are needed.

## Optional serving-head assumption study

`inference_param.prefill_logits: last` selects only the final hidden state of each
sequence for the prefill vocabulary projection and softmax. The default is `all`,
which preserves the original full-prompt output-head calculation. This setting
changes both output-head GEMM/softmax time and output-buffer size through the shared
GEMM shape. It does not truncate prompt attention, projections or FFNs, and it does
not change decode timing. It is supported for single-GPU dense LLM inference only.

The assumption is appropriate when only next-token generation is requested, rather
than logits/log-probabilities for every prompt position. It models selection before
the output head, with no extra gather/copy cost. Other memory lifetimes, full-prompt
transformer activations, hardware costs and allocator assumptions remain inherited.
It is an analytical sensitivity study, not a claim to reproduce an optimized
serving engine. All required evaluations keep the original `all` setting.

Run `python project2_logits_study.py` to compare both policies at prompt 8192,
output 128, batch 16, on the same A100. It also searches the last-token-only maximum
batch using actual simulation and checks both the fitting batch and its failing
neighbor. The dense and hybrid variants use identical head policies. Results and
per-run configurations/logs are written to `output/project2_required/logits/`.

### Serving-head study results

| Head policy | Dense prefill (s) | Sliding prefill (s) | Dense peak (GiB) | Sliding peak (GiB) | Dense max batch | Sliding max batch |
|---|---:|---:|---:|---:|---:|---:|
| Default full-prompt logits | 5.8061 | 4.5776 | 88.2425 | 75.5550 | 14 | 17 |
| Last-token-only logits | 5.0670 | 3.8384 | 29.8519 | 17.1644 | 51 | 117 |

Times and peaks above are for batch 16; maximum batches come from separate capacity
searches. Both policies use prompt 8192, output 128, and the unchanged A100. The
last-token-only boundary is verified at dense batches 51/52 (79.3441/80.7581 GiB)
and sliding batches 117/118 (79.8948/80.5159 GiB). Default batch limits are the
previously reproduced required-evaluation limits. Both default batch-16 rows were
rerun and matched saved values within 1e-12. Decode time is exactly unchanged
between head policies for each attention variant. All 68 tests pass; 2 skip.

The original 14-to-17 result is conditional on the full-prompt logits assumption.
With last-token logits, the modeled maximum rises from 51 to 117 (2.29x), but these
remain analytical capacity boundaries with little runtime headroom. They are not
KV-only capacity estimates: transformer activations and other inherited buffers
still limit capacity. This is why the rough 60/250 estimates are not reproduced.

The default `python reproduce.py` also regenerates this study. Use
`python reproduce.py --suite logits` to run only this comparison, or add `--force`
to recompute completed runs. Matching per-run model/configuration fingerprints
allow the standalone study to resume; a fresh clone has no run cache. The saved
`results/project2_v2/logits_comparison.csv`, `logits_maximum_batches.csv`,
`logits_all_runs.csv`, and `logits_comparison.png/.pdf` map to this comparison.
A linear-interpolation proposal accelerates the bracketed capacity search, but
both final neighboring batches are always simulated; no extrapolated limit is
reported as a result.
