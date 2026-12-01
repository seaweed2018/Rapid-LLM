"""Serving-head ablation must change only prefill head work and memory."""
import copy
from pathlib import Path
import pytest
import yaml
from config import parse_config, validate_configs, LLMInferenceConfig
from inference_timing import TimeCalculationLLMInference
import llm_util


def test_prefill_logits_choice():
    assert LLMInferenceConfig.from_dict({}).prefill_logits == 'all'
    with pytest.raises(ValueError):
        LLMInferenceConfig.from_dict({'prefill_logits': 'bad'})


def test_last_logits_preserves_transformer_and_decode(tmp_path):
    root = Path(__file__).resolve().parents[1]
    base = yaml.safe_load((root/'configs/model-config/course_project/gemma_3_4b_inf.yaml').read_text())
    m = base['model_param']
    m.update(global_batch_size=2, seq_len=144, decode_len=16, hidden_dim=64,
             num_layers=6, intermediate_size=128, vocab_size=4096)
    m['attention'].update(num_heads=4, kv_heads=2, head_dim=16, attention_tile_size=16)
    m['moe'].update(moe_intermediate_size=128, first_k_dense_replace=6)
    results = {}
    shapes = {}
    for mode in ('all','last'):
        data=copy.deepcopy(base)
        data['inference_param']['prefill_logits']=mode
        p=tmp_path/f'{mode}.yaml';p.write_text(yaml.safe_dump(data))
        hw=parse_config(str(root/'configs/hardware-config/course_project/a100_80GB_1gpu.yaml'),'hardware')
        model=parse_config(str(p),'LLM');validate_configs(hw,model)
        tc=TimeCalculationLLMInference(hw,model,'LLM',output_dir=str(tmp_path/mode))
        shapes[mode]=llm_util.process_gemm_shapes(tc,2,128,64,4,2,128,4096)
        metrics=tc.calc_total_inference_time()
        results[mode]=(metrics,tc.memory_peak_gb)
    assert shapes['last']['linear']==(2,64,4096)
    assert shapes['all']['linear']==(256,64,4096)
    for key in shapes['all']:
        if key!='linear':assert shapes['all'][key]==shapes['last'][key]
    assert results['last'][0]['decode_time']==results['all'][0]['decode_time']
    assert results['last'][0]['prefill_time']<results['all'][0]['prefill_time']
    assert results['last'][1]<results['all'][1]
