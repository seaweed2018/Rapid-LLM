#!/usr/bin/env python3
"""Reproduce Project 2 evaluations, capacity searches, case studies, and plots."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
HARDWARE = ROOT / 'configs/hardware-config/course_project/a100_80GB_1gpu.yaml'
MODEL = ROOT / 'configs/model-config/course_project/gemma_3_4b_inf.yaml'


def fingerprint():
    digest = hashlib.sha256()
    for p in sorted(ROOT.glob('*.py')) + [HARDWARE, MODEL, ROOT/'requirements.txt']:
        digest.update(p.name.encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()


def worker(config_path, directory):
    # Separate processes isolate simulator state and log files for every case.
    import config
    from inference_timing import TimeCalculationLLMInference
    hw = config.parse_config(str(HARDWARE), 'hardware')
    model = config.parse_config(str(config_path), 'LLM')
    config.validate_configs(hw, model)
    tc = TimeCalculationLLMInference(hw, model, 'LLM', output_dir=str(directory))
    metrics = tc.calc_total_inference_time()
    decode_len = model.model_config.decode_len
    row = {
        'prefill_seconds': metrics['prefill_time'],
        'decode_seconds': metrics['decode_time'],
        'decode_ms_per_token': 1000 * metrics['decode_time'] / decode_len,
        'aggregate_decode_tokens_per_second': model.model_config.global_batch_size * decode_len / metrics['decode_time'],
        'peak_memory_gib': tc.memory_peak_gb,
        'capacity_gib': tc.memory_capacity_per_device_gb,
        'fits': not tc.memory_capacity_exceeded,
        'total_seconds': metrics['total_inference_time'],
    }
    (directory/'metrics.json').write_text(json.dumps(row, indent=2)+'\n')


def run_case(variant, output_tokens, batch, args, source_hash, prompt=8192, window=1024):
    import yaml
    name = f'{variant}_out{output_tokens}_batch{batch}'
    if prompt != 8192 or window != 1024:
        name += f'_prompt{prompt}_window{window}'
    directory = args.output/name
    directory.mkdir(parents=True, exist_ok=True)
    data = yaml.safe_load(MODEL.read_text())
    data['model_param'].update(global_batch_size=batch, seq_len=prompt+output_tokens, decode_len=output_tokens)
    if variant == 'dense':
        data['model_param']['attention'].pop('window')
    else:
        data['model_param']['attention']['window']['window_size'] = window
    config_text = yaml.safe_dump(data, sort_keys=False)
    config_path = directory/'model.yaml'
    result_path = directory/'result.json'
    config_hash = hashlib.sha256(config_text.encode()).hexdigest()
    if not args.force and result_path.exists():
        row = json.loads(result_path.read_text())
        if row.get('source_sha256') == source_hash and row.get('config_sha256') == config_hash:
            print(f'Cached {name}', flush=True)
            return row
    config_path.write_text(config_text)
    print(f'Running {name}', flush=True)
    with (directory/'run.log').open('w') as log:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker', str(config_path), str(directory)],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    row = json.loads((directory/'metrics.json').read_text())
    row.update(variant=variant, output_tokens=output_tokens, batch=batch, prompt_tokens=prompt, window_tokens=window if variant == "sliding" else 0,
               source_sha256=source_hash, config_sha256=config_hash)
    result_path.write_text(json.dumps(row, indent=2)+'\n')
    print(f"Finished {name}: peak {row['peak_memory_gib']:.3f} GiB; fits={row['fits']}", flush=True)
    return row


def required_and_capacity(variant, output_tokens, args, source_hash):
    # Memory for this fixed single-GPU graph is monotone in batch. Walk from
    # required batch 16 to the boundary, checking BOTH Bmax and Bmax+1.
    baseline = run_case(variant, output_tokens, 16, args, source_hash)
    checked = [baseline]
    if baseline['fits']:
        batch = 17
        while True:
            row = run_case(variant, output_tokens, batch, args, source_hash)
            checked.append(row)
            if not row['fits']:
                maximum = batch - 1
                break
            batch += 1
    else:
        batch = 15
        while batch >= 1:
            row = run_case(variant, output_tokens, batch, args, source_hash)
            checked.append(row)
            if row['fits']:
                break
            batch -= 1
        maximum = batch
    return baseline, dict(variant=variant, output_tokens=output_tokens,
                          maximum_batch=maximum,
                          fitting_peak_gib=next((r['peak_memory_gib'] for r in checked if r['batch']==maximum), None),
                          next_batch=maximum+1,
                          next_batch_peak_gib=next(r['peak_memory_gib'] for r in checked if r['batch']==maximum+1)), checked


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'output/project2_required')
    parser.add_argument('--jobs', type=int, choices=(1,2), default=2)
    parser.add_argument('--suite', choices=('all','required','studies','logits'), default='all')
    parser.add_argument('--force', action='store_true', help='Recompute instead of reusing matching cached results')
    args=parser.parse_args()
    args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    source_hash=fingerprint()
    (args.output/'environment.txt').write_text(sys.version+'\n'+subprocess.check_output([sys.executable,'-m','pip','freeze'], text=True))
    if args.suite in ('all', 'required'):
        tasks=[(v,o) for o in (128,256) for v in ('dense','sliding')]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures=[pool.submit(required_and_capacity,v,o,args,source_hash) for v,o in tasks]
            results=[f.result() for f in futures]
        write_csv(args.output/'required_results.csv',[r[0] for r in results])
        write_csv(args.output/'maximum_batches.csv',[r[1] for r in results])
        write_csv(args.output/'all_runs.csv',[row for r in results for row in r[2]])
    if args.suite in ('all', 'studies'):
        # Batch 4 keeps the prompt-length comparisons within memory capacity.
        specs=[(v,p,1024) for p in (512,1024,4096,8192,16384) for v in ('dense','sliding')]
        specs += [('sliding',8192,w) for w in (256,4096,16384)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures=[pool.submit(run_case,v,128,4,args,source_hash,p,w) for v,p,w in specs]
            studies=[f.result() for f in futures]
        write_csv(args.output/'case_studies.csv',studies)
    if args.suite == 'all':
        from project2_validation import run_validation
        run_validation(args.output/'validation')
    if args.suite in ('all', 'logits'):
        from project2_logits_study import run_study
        run_study(args.output/'logits', force=args.force)
    from project2_plots import make_plots
    make_plots(args.output, args.suite)
    print(f'Results saved to {args.output}',flush=True)


if __name__=='__main__':
    main()
