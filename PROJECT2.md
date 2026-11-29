# Project 2: sliding-window attention

Core implementation and required evaluations are complete. Use Python 3.12 and the course README setup instructions.

The model's existing `attention.window` block selects the window and layer pattern.
Window size includes the current token. Every sixth layer is global, giving 29 local
and 5 global layers for the supplied 34-layer Gemma configuration. A missing window
block preserves dense behavior.

- Decode prices local attention at `min(context, window)`; projections and FFNs keep
  their original dimensions. H4 applies the appropriate timing to each layer.
- Prefill counts FlashAttention tiles intersecting the causal sliding band. Boundary
  tiles are charged in full, consistent with the original dense tiled model. All
  prompt tokens still pass through projections and FFNs.
- H3 provides per-layer KV-cache capacity, capped only for local layers.
- Decode sampling adds the window-saturation boundary when it falls within generation.

The implementation targets single-GPU dense inference with FlashAttention prefill.
Training, MoE, MLA and sharded local attention are not supported. Energy estimates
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

Validation: `python -m pytest -q`. Added checks enumerate a causal mask independently
of the tile-count implementation, verify the Gemma pattern and saturation samples,
and check real per-layer memory estimates against analytical byte counts.

Remaining submission work: additional case studies, presentation plots, extending
the reproduction script to include those studies, and a fresh-clone reproduction check.

## Required-evaluation reproduction

After the setup in README.md, run:

```sh
python reproduce.py
```

This runs both required output lengths (128 and 256), dense versus sliding-window,
at batch 16, then searches for the largest fitting batch separately for each case.
The search checks the memory boundary on both sides. Hardware stays unchanged.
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
Additional case studies and presentation plots are not yet included in this script.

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
