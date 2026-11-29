"""Standalone PNG/PDF figures generated only from saved experiment CSVs."""
import csv
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'rapid_llm_matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE='#2563a6'
ORANGE='#d77722'


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(fig, folder, name, note):
    fig.text(.5,.015,note,ha='center',fontsize=9,color='#475569')
    fig.subplots_adjust(left=.07, right=.98, bottom=.21, top=.77, wspace=.38)
    fig.canvas.draw()
    for extension in ('png','pdf'):
        fig.savefig(folder/f'{name}.{extension}',dpi=180,facecolor='white')
    plt.close(fig)


def make_plots(directory, suite='all'):
    directory=Path(directory)
    plots=directory/'plots';plots.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','axes.grid':True,'grid.alpha':.18})
    if suite in ('all','studies'):
        rows=read_rows(directory/'case_studies.csv')
        fig,axes=plt.subplots(1,3,figsize=(14,4.5))
        metrics=[('prefill_seconds','Prefill time','Seconds'),
                 ('decode_ms_per_token','Decode latency','ms / token / request'),
                 ('peak_memory_gib','Peak memory','GiB')]
        for ax,(key,title,unit) in zip(axes,metrics):
            for variant,color,label in [('dense',BLUE,'Dense'),('sliding',ORANGE,'Sliding (w=1,024)')]:
                subset=sorted([r for r in rows if r['variant']==variant and
                               (variant=='dense' or int(r['window_tokens'])==1024)],key=lambda r:int(r['prompt_tokens']))
                ax.plot([int(r['prompt_tokens']) for r in subset],[float(r[key]) for r in subset],
                        marker='o',color=color,label=label)
            ax.set(title=title,xlabel='Prompt tokens',ylabel=unit,xscale='log',ylim=(0,None))
            ax.set_xticks([512,1024,4096,8192,16384],['512','1k','4k','8k','16k'])
            ax.set_xlim(400,22000)
        for ax in axes:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
            ax.tick_params(axis='x', labelsize=9)
        axes[0].legend(fontsize=9)
        fig.suptitle('Longer prompts increase the benefit of local attention',fontweight='bold')
        save(fig,plots,'prompt_length','A100 80 GiB model • batch 4 • output 128 • analytical estimates, not GPU measurements')

        fig,axes=plt.subplots(1,3,figsize=(14,4.5))
        subset=sorted([r for r in rows if r['variant']=='sliding' and int(r['prompt_tokens'])==8192],key=lambda r:int(r['window_tokens']))
        dense=next(r for r in rows if r['variant']=='dense' and int(r['prompt_tokens'])==8192)
        for ax,(key,title,unit) in zip(axes,metrics):
            ax.plot([int(r['window_tokens']) for r in subset],[float(r[key]) for r in subset],
                    marker='o',color=ORANGE,label='Sliding')
            ax.axhline(float(dense[key]),color=BLUE,linestyle='--',label='Dense')
            ax.set(title=title,xlabel='Window tokens',ylabel=unit,xscale='log',ylim=(0,None))
            ax.set_xticks([256,1024,4096,16384],['256','1k','4k','16k'])
            ax.set_xlim(200,22000)
        for ax in axes:
            ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
            ax.tick_params(axis='x', labelsize=9)
        axes[0].legend(fontsize=9)
        fig.suptitle('Window size trades modeled cost against attention reach',fontweight='bold')
        save(fig,plots,'window_size','Prompt 8,192 • batch 4 • output 128 • model accuracy is not measured by this simulator')
    if suite in ('all','required'):
        rows=read_rows(directory/'required_results.csv')
        limits=read_rows(directory/'maximum_batches.csv')
        fig,axes=plt.subplots(1,3,figsize=(14,4.5))
        for index,out in enumerate((128,256)):
            for variant,offset,color in [('dense',-.18,BLUE),('sliding',.18,ORANGE)]:
                row=next(r for r in rows if r['variant']==variant and int(r['output_tokens'])==out)
                cap=next(r for r in limits if r['variant']==variant and int(r['output_tokens'])==out)
                values=[float(row['decode_ms_per_token']),float(row['peak_memory_gib']),int(cap['maximum_batch'])]
                for ax,value in zip(axes,values):
                    bars=ax.bar(index+offset,value,width=.34,color=color,label=variant.capitalize() if index==0 else None)
                    ax.bar_label(bars,fmt='%.2f' if ax!=axes[2] else '%d',padding=3,fontsize=9,bbox=dict(facecolor='white',edgecolor='none',pad=0.3))
        for ax,title,ylabel in zip(axes,['Batch-16 decode latency','Batch-16 peak memory','Maximum fitting batch'],['ms / token / request','GiB','Requests']):
            ax.set(title=title,ylabel=ylabel,xlabel='Output tokens',xticks=[0,1],xticklabels=['128','256'])
            ax.set_ylim(0,ax.get_ylim()[1]*1.18)
        axes[0].legend(fontsize=9)
        axes[1].axhline(80,color='#b91c1c',linestyle='--',linewidth=1)
        fig.suptitle('Required evaluation: sliding attention reduces time and memory',fontweight='bold')
        save(fig,plots,'required_comparison','Prompt 8,192 • modeled A100 • dense batch 16 exceeds memory: its timing is hypothetical')
