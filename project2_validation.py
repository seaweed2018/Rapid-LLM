"""Compare retained KV capacity with Mistral 7B, section 2 (arXiv:2310.06825).

This is a published analytical cache-capacity comparison, not GPU timing validation.
"""
import copy
import csv
from pathlib import Path
import yaml
from config import parse_config, validate_configs
from inference_timing import TimeCalculationLLMInference
from memory_estimation import MemoryEstimator

ROOT = Path(__file__).resolve().parent
SOURCE = 'https://arxiv.org/html/2310.06825v1#S2'


def run_validation(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load((ROOT/'configs/model-config/course_project/gemma_3_4b_inf.yaml').read_text())
    m = base['model_param']
    # Mistral 7B Table 1; batch 1 and two-byte KV storage are our normalization.
    m.update(model_id='mistral_7b_cache_validation', global_batch_size=1,
             hidden_dim=4096, num_layers=32, vocab_size=32000,
             intermediate_size=14336, tied_embeddings=False, seq_len=32769, decode_len=1)
    m['attention'].update(num_heads=32, kv_heads=8, head_dim=128)
    m['moe'].update(moe_intermediate_size=14336, first_k_dense_replace=32)
    rows = []
    for variant in ('dense', 'sliding'):
        data = copy.deepcopy(base)
        attn = data['model_param']['attention']
        if variant == 'dense':
            attn.pop('window', None)
        else:
            # No global layer in this 32-layer capacity fixture.
            attn['window'] = dict(window_size=4096, local_global_interval=33, last_layer_global=False)
        config_path = output/f'mistral_cache_{variant}.yaml'
        config_path.write_text(yaml.safe_dump(data))
        hw = parse_config(str(ROOT/'configs/hardware-config/course_project/a100_80GB_1gpu.yaml'), 'hardware')
        model = parse_config(str(config_path), 'LLM')
        validate_configs(hw, model)
        timing = TimeCalculationLLMInference(hw, model, 'LLM', output_dir=str(output))
        memory = MemoryEstimator(timing).build_memory_data(
            mode='inference', batch_size=1, seq_len=1, kv_cache_tokens=32768)
        sizes = memory['kv_cache_bytes_by_layer']
        total = sum(sizes) if sizes is not None else 32 * memory['kv_cache_bytes_per_layer']
        rows.append(dict(variant=variant, context_tokens=32768, window_tokens=4096,
                         batch=1, kv_bytes_per_element=timing.precision.kv_cache,
                         kv_bytes=total, kv_gib=total/2**30, source=SOURCE))
    ratio = rows[0]['kv_bytes']/rows[1]['kv_bytes']
    for row in rows:
        row.update(published_reduction=8.0, modeled_reduction=ratio,
                   relative_error=abs(ratio-8)/8)
    with (output/'published_validation.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if ratio != 8 or rows[0]['kv_gib'] != 4 or rows[1]['kv_gib'] != .5:
        raise AssertionError(f'Unexpected Mistral cache capacity: {rows}')
    print(f'Published cache validation: {ratio:g}x reduction (paper: 8x)', flush=True)
    return rows


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'output/project2_required/validation')
    run_validation(parser.parse_args().output)
