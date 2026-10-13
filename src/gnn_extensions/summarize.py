"""Generate a small static research figure and machine-readable summary table."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    root=Path(__file__).resolve().parents[2]
    real=json.loads((root/'results/pilot_residual.json').read_text())
    controlled=json.loads((root/'results/controlled.json').read_text())
    context=json.loads((root/'results/controlled_context.json').read_text())
    rows=[]
    for task,summary in [('real_pdb_initial',json.loads((root/'results/pilot.json').read_text())['summary']),
                         ('real_pdb_residual',real['summary']),
                         *[(k,v['summary']) for k,v in controlled['tasks'].items()],
                         *[(k,v['summary']) for k,v in context['tasks'].items()]]:
        for variant,value in summary.items():
            rows.append(dict(task=task,variant=variant,ap_mean=value['ap']['mean'],ap_std=value['ap']['std'],
                             f1_mean=value['f1']['mean'],params=value['params']))
    with (root/'results/summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    panels=[('Synthetic local patterns',controlled['tasks']['neighborhood']['summary'],['baseline','capacity','graph_patch']),
            ('Synthetic fine local patterns',context['tasks']['fine_context']['summary'],['baseline','dense_mlp','graph_decoder']),
            ('Real PDB pilot',real['summary'],['baseline','graph_patch','graph_decoder','combined'])]
    names={'baseline':'Baseline','capacity':'Extra MLP','graph_patch':'Patch GNN','dense_mlp':'Dense MLP',
           'graph_decoder':'Graph decoder','combined':'Both GNNs'}
    colors={'baseline':'#687482','capacity':'#adb7c2','graph_patch':'#256d9c','dense_mlp':'#adb7c2',
            'graph_decoder':'#6a4c93','combined':'#008570'}
    fig,axes=plt.subplots(1,3,figsize=(13,4.4),layout='constrained')
    for ax,(title,summary,variants) in zip(axes,panels):
        means=[summary[v]['ap']['mean'] for v in variants]
        std=[summary[v]['ap']['std'] or 0 for v in variants]
        bars=ax.bar(np.arange(len(variants)),means,yerr=std,capsize=4,width=.65,color=[colors[v] for v in variants])
        ax.set_xticks(np.arange(len(variants)),[names[v] for v in variants],rotation=20,ha='right')
        ax.set_ylim(0,1.12);ax.set_title(title,fontweight='bold');ax.set_ylabel('Average precision (AP)')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        for bar,mean,error in zip(bars,means,std):
            ax.text(bar.get_x()+bar.get_width()/2,mean+error+.025,f'{mean:.3f}',ha='center',fontsize=10)
    fig.suptitle('GNN component tests: mechanism gains do not establish biological gains',fontsize=14,fontweight='bold')
    fig.savefig(root/'results/comparison.png',dpi=180)
    print('Wrote results/summary.csv and results/comparison.png')


if __name__=='__main__':main()
