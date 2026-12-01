"""Compare inherited full-prompt logits with last-token-only serving logits."""
import concurrent.futures
import json
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import yaml
from reproduce import ROOT, MODEL, fingerprint, write_csv


def model_fingerprint():
    digest=hashlib.sha256()
    for path in sorted(ROOT.glob("*.py")):
        if path.name in ("project2_logits_study.py", "reproduce.py"):
            continue
        digest.update(path.name.encode());digest.update(path.read_bytes())
    digest.update((ROOT/"configs/hardware-config/course_project/a100_80GB_1gpu.yaml").read_bytes())
    return digest.hexdigest()


def run_study(output, force=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    source_hash=fingerprint()
    model_hash=model_fingerprint()

    def variant_study(variant):
        checked={}
        def run(mode,batch):
            key=(mode,batch)
            if key in checked:return checked[key]
            directory=output/f'{variant}_{mode}_batch{batch}'
            directory.mkdir(parents=True,exist_ok=True)
            data=yaml.safe_load(MODEL.read_text())
            data['model_param'].update(global_batch_size=batch,seq_len=8320,decode_len=128)
            data['inference_param']['prefill_logits']=mode
            if variant=='dense':data['model_param']['attention'].pop('window')
            path=directory/'model.yaml'
            config_text=yaml.safe_dump(data)
            stamp=directory/'model.sha256'
            reusable=(not force and path.exists() and path.read_text()==config_text and
                      stamp.exists() and stamp.read_text()==model_hash and
                      (directory/'metrics.json').exists())
            path.write_text(config_text)
            print(f'Logits study: {variant}, {mode}, batch {batch}',flush=True)
            if not reusable:
                with (directory/'run.log').open('w') as log:
                    subprocess.run([sys.executable,str(ROOT/'reproduce.py'),'--worker',str(path),str(directory)],
                                   cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                stamp.write_text(model_hash)
            row=json.loads((directory/'metrics.json').read_text())
            row.update(variant=variant,prefill_logits=mode,batch=batch,source_sha256=source_hash)
            checked[key]=row
            return row
        baseline=run('all',16)
        last=run('last',16)
        # Bracket actual peaks, then choose trials by interpolation; verify both neighbors.
        low=0; high=16
        while run('last',high)['fits']:
            low=high;high*=2
        while high-low>1:
            lo_mem=run('last',low)['peak_memory_gib'] if low else 0
            hi_mem=run('last',high)['peak_memory_gib']
            capacity=last['capacity_gib']
            estimate=low+math.floor((capacity-lo_mem)/(hi_mem-lo_mem)*(high-low))
            mid=max(low+1,min(high-1,estimate))
            if run('last',mid)['fits']:low=mid
            else:high=mid
        boundary=dict(variant=variant,prefill_logits='last',maximum_batch=low,
                      fitting_peak_gib=run('last',low)['peak_memory_gib'] if low else None,
                      next_batch=high,next_batch_peak_gib=run('last',high)['peak_memory_gib'])
        return [baseline,last],boundary,list(checked.values())
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(variant_study,('dense','sliding')))
    write_csv(output/'logits_comparison.csv',[row for result in results for row in result[0]])
    write_csv(output/'logits_maximum_batches.csv',[r[1] for r in results])
    write_csv(output/'logits_all_runs.csv',[row for result in results for row in result[2]])
    plot_study(output)
    print('Logits study complete',flush=True)


def plot_study(output):
    from project2_plots import read_rows, plt, BLUE, ORANGE
    rows=read_rows(output/'logits_comparison.csv')
    fig, axes=plt.subplots(1,2,figsize=(11,4.8))
    for ax,metric,title,unit in zip(axes,('prefill_seconds','peak_memory_gib'),
                                   ('Prefill time','Peak memory'),('Seconds','GiB')):
        for variant,offset,color in [('dense',-.18,BLUE),('sliding',.18,ORANGE)]:
            vals=[float(next(r for r in rows if r['variant']==variant and r['prefill_logits']==mode)[metric])
                  for mode in ('all','last')]
            bars=ax.bar([offset,1+offset],vals,width=.34,color=color,label=variant.capitalize())
            ax.bar_label(bars,fmt='%.2f',padding=3)
        ax.set(title=title,ylabel=unit,xticks=[0,1],xticklabels=['Full-prompt logits','Last-token logits'])
        ax.set_ylim(0,ax.get_ylim()[1]*1.18)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend()
    axes[1].axhline(80,color='#a63232',linestyle='--',linewidth=1)
    fig.suptitle('Output-head assumptions materially affect the comparison',fontweight='bold')
    fig.text(.5,.03,'Gemma 3 4B · A100 · batch 16 · prompt 8,192 · output 128\nAnalytical estimates; default dense case exceeds capacity.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.12,1,.93))
    for extension in ('png','pdf'):
        fig.savefig(output/f'logits_comparison.{extension}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'output/project2_required/logits')
    parser.add_argument('--force', action='store_true')
    args=parser.parse_args()
    run_study(args.output.resolve(), force=args.force)
