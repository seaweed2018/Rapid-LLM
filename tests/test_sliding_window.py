from types import SimpleNamespace
import pytest
from sliding_window import causal_tiles, layer_kinds
from simulate_inference_graph import DecodeGraph

@pytest.mark.parametrize('length', [1, 7, 128, 129, 257])
@pytest.mark.parametrize('window', [1, 3, 128, 1024])
def test_tile_count_matches_explicit_causal_mask(length, window):
    # Independent enumeration of valid token pairs, grouped by physical tile.
    tiles = {(q // 64, k // 128) for q in range(length)
             for k in range(max(0, q-window+1), q+1)}
    assert causal_tiles(length, 64, 128, window) == len(tiles)
    if window >= length:
        assert causal_tiles(length, 64, 128, window) == causal_tiles(length, 64, 128)


def test_gemma_layer_pattern_and_last_layer_override():
    w = SimpleNamespace(window_size=1024, local_global_interval=6, last_layer_global=False)
    kinds = layer_kinds(w, 34)
    assert [i for i,k in enumerate(kinds) if k == 'dense'] == [5,11,17,23,29]
    assert kinds.count('local') == 29
    w.last_layer_global = True
    assert layer_kinds(w,34)[-1] == 'dense'
    w.local_global_interval = 1
    assert set(layer_kinds(w,34)) == {'dense'}


def test_decode_sampling_captures_window_saturation():
    graph = object.__new__(DecodeGraph)
    graph.config = SimpleNamespace(seq_len=1000, decode_len=128, sample_every=128, num_layers=34)
    graph.model_config = SimpleNamespace(model_config=SimpleNamespace(attention=SimpleNamespace(
        window=SimpleNamespace(window_size=1024, local_global_interval=6, last_layer_global=False))))
    points = graph._generate_sample_points()
    assert {0,22,23,24,127}.issubset(points)
    assert len(points) == len(set(points))


@pytest.mark.parametrize('window_size, interval, layers, last_global', [
    (1024, 1, 34, False),
    (1128, 6, 34, False),
    (2048, 6, 34, False),
    (1001, 6, 34, False),
    (1024, 6, 1, True),
])
def test_decode_sampling_neutral_or_already_saturated(window_size, interval, layers, last_global):
    graph = object.__new__(DecodeGraph)
    graph.config = SimpleNamespace(seq_len=1000, decode_len=128, sample_every=128, num_layers=layers)
    graph.model_config = SimpleNamespace(model_config=SimpleNamespace(attention=SimpleNamespace(
        window=SimpleNamespace(window_size=window_size, local_global_interval=interval,
                               last_layer_global=last_global))))
    assert graph._generate_sample_points() == [0, 127]


def test_actual_memory_estimator_caps_only_local_layers(tmp_path):
    from pathlib import Path
    from config import parse_config
    from inference_timing import TimeCalculationLLMInference
    from memory_estimation import MemoryEstimator
    root = Path(__file__).resolve().parents[1]
    hw = parse_config(str(root/'configs/hardware-config/course_project/a100_80GB_1gpu.yaml'), 'hardware')
    model = parse_config(str(root/'configs/model-config/course_project/gemma_3_4b_inf.yaml'), 'LLM')
    tc = TimeCalculationLLMInference(hw, model, 'LLM', output_dir=str(tmp_path))
    estimator = MemoryEstimator(tc)
    data = estimator.build_memory_data(mode='inference', batch_size=16, seq_len=1, kv_cache_tokens=8192)
    sizes = data['kv_cache_bytes_by_layer']
    per_token = 16 * 4 * 256 * 2 * tc.precision.kv_cache
    assert sum(sizes) == per_token * (29 * 1024 + 5 * 8192)
    assert sizes[0] == per_token * 1024
    assert sizes[5] == per_token * 8192
    small = estimator.build_memory_data(mode='inference', batch_size=16, seq_len=1, kv_cache_tokens=512)
    assert set(small['kv_cache_bytes_by_layer']) == {per_token * 512}
    model.model_config.attention.window = None
    dense = estimator.build_memory_data(mode='inference', batch_size=16, seq_len=1, kv_cache_tokens=8192)
    assert dense['kv_cache_bytes_by_layer'] is None
    assert dense['kv_cache_bytes_per_layer'] == per_token * 8192


def test_end_to_end_wide_window_equals_dense_and_narrow_window_saves(tmp_path):
    import copy
    from pathlib import Path
    import yaml
    from config import parse_config, validate_configs
    from inference_timing import TimeCalculationLLMInference
    root = Path(__file__).resolve().parents[1]
    base = yaml.safe_load((root/'configs/model-config/course_project/gemma_3_4b_inf.yaml').read_text())
    m=base['model_param']
    m.update(global_batch_size=2, seq_len=144, decode_len=16, hidden_dim=64,
             num_layers=6, intermediate_size=128, vocab_size=512)
    m['attention'].update(num_heads=4, kv_heads=2, head_dim=16, attention_tile_size=16)
    m['moe'].update(moe_intermediate_size=128, first_k_dense_replace=6)
    results={}
    for name, window in [('dense',None),('wide',1024),('narrow',32),('boundary',136),('exact',144),('all_global',32)]:
        data=copy.deepcopy(base)
        if window is None:
            data['model_param']['attention'].pop('window')
        else:
            data['model_param']['attention']['window']['window_size']=window
            if name == 'all_global':
                data['model_param']['attention']['window']['local_global_interval']=1
        p=tmp_path/f'{name}.yaml';p.write_text(yaml.safe_dump(data))
        hw=parse_config(str(root/'configs/hardware-config/course_project/a100_80GB_1gpu.yaml'),'hardware')
        model=parse_config(str(p),'LLM');validate_configs(hw,model)
        tc=TimeCalculationLLMInference(hw,model,'LLM',output_dir=str(tmp_path/name))
        metrics=tc.calc_total_inference_time()
        results[name]=(metrics,tc.memory_peak_gb)
    for field in ['prefill_time','decode_time','total_inference_time']:
        assert results['wide'][0][field] == pytest.approx(results['dense'][0][field],rel=1e-12)
    # Tiny decode GEMMs can change tile utilization; speed need not be monotone.
    assert results['narrow'][0]['prefill_time'] < results['dense'][0]['prefill_time']
    assert results['wide'][1] == pytest.approx(results['dense'][1])
    assert results['narrow'][1] < results['dense'][1]
    # Fetch accounting uses the original dense trapezoid convention.
    field = 'kv_cache_decode_fetch_bytes'
    for name in ('wide', 'exact', 'all_global'):
        assert results[name][0][field] == results['dense'][0][field]
    per_token = 2 * 2 * 16 * 2 * tc.precision.kv_cache
    global_sum = 16 * (128 + 144) // 2
    assert results['dense'][0][field] == per_token * 6 * global_sum
    assert results['narrow'][0][field] == per_token * (global_sum + 5 * 16 * 32)
    local_sum = 8 * (128 + 136) // 2 + 8 * 136
    assert results['boundary'][0][field] == per_token * (global_sum + 5 * local_sum)
