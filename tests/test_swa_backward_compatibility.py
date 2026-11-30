
"""SWA must not override the original Dense/MoE timing selection."""
from pathlib import Path

import pytest
import yaml

from config import parse_config, validate_configs
from inference_timing import TimeCalculationLLMInference


def test_disabled_swa_preserves_moe_layer_timings(tmp_path):
    root = Path(__file__).resolve().parents[1]
    hw_path = root / 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml'
    model_path = root / 'configs/model-config/course_project/qwen3_30b_a3b_inf.yaml'
    data = yaml.safe_load(model_path.read_text())
    m = data['model_param']

    # Small regression fixture, not a benchmark of the full Qwen model.
    m.update(global_batch_size=2, seq_len=132, decode_len=4,
             hidden_dim=64, num_layers=4, intermediate_size=128, vocab_size=512)

    m['attention'].update(num_heads=4, kv_heads=2, head_dim=16, attention_tile_size=16)
    m['attention'].pop('window', None)

    m['moe'].update(num_experts=4, top_k=2, moe_intermediate_size=32,
                    first_k_dense_replace=1)

    config_path = tmp_path / 'model.yaml'
    config_path.write_text(yaml.safe_dump(data))

    hw = parse_config(str(hw_path), 'hardware')
    model = parse_config(str(config_path), 'LLM')
    validate_configs(hw, model)

    tc = TimeCalculationLLMInference(hw, model, 'LLM', output_dir=str(tmp_path))
    graphs, _ = tc.prepare_decode_graphs(batch_size=2, total_seq_len=129)
    decode_graph = graphs[0]

    tc.calc_total_inference_time()

    for graph in (decode_graph, tc.pipeline_graph):
        assert graph.moe_layer_mask == [False, True, True, True]

        dense = graph.comp_times['transformer_f_dense']
        moe = graph.comp_times['transformer_f_moe']

        assert dense != moe
        assert not graph.layer_time_f, 'H4 must be inactive when SWA is disabled'

        actual = [graph._layer_time(i, graph.layer_time_f, dense, moe) for i in range(4)]

        assert actual == pytest.approx([dense, moe, moe, moe], rel=1e-12)
