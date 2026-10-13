"""Summarize recorded runs without fitting or selecting models."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--prefix',default='results/asep_surface')
    p.add_argument('--interval',choices=['family_four','unadjusted'],default='family_four')
    p.add_argument('--require-complete',action='store_true',help='Reject incomplete declared variant/seed grids and missing surface contrasts')
    args=p.parse_args();root=Path(__file__).resolve().parents[2]
    data=json.loads((root/args.input).read_text());runs=data['runs']
    if not runs:raise ValueError('No completed runs to summarize')
    run_keys=[(r['variant'],r['seed']) for r in runs]
    if len(set(run_keys))!=len(run_keys):raise ValueError('Duplicate variant/seed runs would bias averages')
    test_flags=['test' in r for r in runs]
    if any(test_flags)!=all(test_flags):raise ValueError('Cannot mix runs with and without held-out test evaluation')
    split='test' if all(test_flags) else 'val'
    if data['config'].get('phase')=='confirm' and split!='test':raise ValueError('Confirmation runs require held-out test evaluation')
    expected=[(v,s) for v in data['config']['variants'] for s in data['config']['seeds']]
    if set(run_keys)-set(expected):raise ValueError('Runs differ from declared variant/seed grid')
    missing=[{'variant':v,'seed':s} for v,s in expected if (v,s) not in set(run_keys)]
    if args.require_complete and missing:raise ValueError(f'Incomplete declared run grid: {missing}')
    variants=list(dict.fromkeys(r['variant'] for r in runs));summary={};rows=[]
    for v in variants:
        selected=[r for r in runs if r['variant']==v]
        if len({r['params'] for r in selected})!=1:raise ValueError(f'Parameter count changes across seeds: {v}')
        item={'seeds':[r['seed'] for r in selected],'params':selected[0]['params']}
        for metric in ['ap','auc','f1','mcc']:
            values=[r[split][metric] for r in selected]
            if not np.isfinite(values).all():raise ValueError(f'Nonfinite metric {metric}: {v}')
            item[metric]={'mean':float(np.mean(values)),'std':float(np.std(values,ddof=1)) if len(values)>1 else None,'values':values}
        swap=[r['antibody_swap_mae'] for r in selected if r.get('antibody_swap_mae') is not None]
        item['antibody_swap_mae']=float(np.mean(swap)) if swap else None
        swap_ap=[r['antibody_swap_ap'] for r in selected if r.get('antibody_swap_ap') is not None]
        item['antibody_swap_ap']=float(np.mean(swap_ap)) if swap_ap else None
        item['mean_seconds']=float(np.mean([r['seconds'] for r in selected]))
        item['best_epochs']=[r['best_epoch'] for r in selected]
        if split=='test':
            unseen=[r['test_unseen_exact_antigen']['ap'] for r in selected if r.get('test_unseen_exact_antigen') is not None]
            item['unseen_exact_antigen_ap']=float(np.mean(unseen)) if unseen else None
        summary[v]=item
        rows.append({'variant':v,'seeds':len(selected),'params':item['params'],
                     **{f'{m}_{s}':item[m][s] for m in ['ap','auc','f1','mcc'] for s in ['mean','std']}})
    comparisons=['graph_fusion_minus_baseline','graph_fusion_minus_fusion_mlp',
                 'coupled_graph_minus_baseline','coupled_graph_minus_coupled_capacity']
    paired=data.get(f'paired_{split}_ap',{})
    available=[k for k in comparisons if k in paired]
    is_surface=data['config'].get('surface',False) or 'baseline' in data['config']['variants']
    missing_contrasts=[k for k in comparisons if k not in available] if is_surface else []
    if args.require_complete and missing_contrasts:raise ValueError(f'Missing prespecified surface contrasts: {missing_contrasts}')
    interval_field='ci95_family_four' if args.interval=='family_four' else 'ci95'
    for key in available:
        if interval_field not in paired[key]:raise ValueError(f'Missing selected interval {interval_field}: {key}')
    result={'protocol':data['protocol'],'split':split,'counts':{k:len(v) for k,v in data['split'].items()},
            'config':data['config'],'summary':summary,'paired_ap':data.get(f'paired_{split}_ap',{}),
            'complete_declared_run_grid':not missing,'missing_runs':missing,'missing_primary_contrasts':missing_contrasts,
            'primary_surface_contrasts':{k:paired[k] for k in available},'plotted_interval_field':interval_field,
            'interval_policy':('98.75% marginal bootstrap intervals; nominal 95% Bonferroni family coverage for four prespecified contrasts'
                               if args.interval=='family_four' else 'Unadjusted 95% bootstrap intervals'),
            'source_hashes':data.get('hashes'),'frozen_protocol_sha256':data.get('frozen_protocol_sha256'),
            'limits':['Component benchmark; no dMaSIF or SurfBind generative pretraining.',
                      'Bootstrap clusters use exact antigen sequences, not homology families.',
                      'Seed standard deviations and bootstrap intervals measure different uncertainties.',
                      'Validation results are development evidence, not held-out confirmation.']}
    prefix=root/args.prefix;prefix.parent.mkdir(parents=True,exist_ok=True)
    prefix.with_suffix('.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    with prefix.with_suffix('.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    labels={'baseline':'Surface baseline','graph_fusion':'Residue–surface GNN','fusion_mlp':'Fusion MLP control',
            'coupled_graph':'Partner-conditioned GNN','coupled_capacity':'Coupled MLP control',
            'attention_graph':'Attention control','node_graph':'Residue GNN','paired_graph':'Coupled GNN',
            'paired_capacity':'Coupled MLP control','shuffled_graph':'Shuffled graph'}
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={'width_ratios':[1.25,1]})
    y=np.arange(len(variants));means=[summary[v]['ap']['mean'] for v in variants]
    sd=[summary[v]['ap']['std'] or 0 for v in variants]
    colors=['#117C83' if v in ['graph_fusion','coupled_graph','node_graph','paired_graph'] else '#8997AB' for v in variants]
    axes[0].barh(y,means,xerr=sd,color=colors,capsize=3)
    axes[0].set_yticks(y,[labels.get(v,v) for v in variants]);axes[0].invert_yaxis()
    axes[0].set_xlim(0,max(means)*1.3);axes[0].set_xlabel(f'Macro AP ({split}); mean ± seed SD')
    for i,key in enumerate(available):
        r=result['paired_ap'][key];low,high=r[interval_field];delta=r['delta']
        # Draw endpoints directly; bootstrap intervals need not contain delta.
        axes[1].hlines(i,low,high,color='#117C83')
        axes[1].plot([low,high],[i,i],'|',color='#117C83',markersize=8)
        axes[1].plot(delta,i,'o',color='#117C83')
    axes[1].axvline(0,color='#666',linestyle='--',linewidth=1)
    axes[1].set_yticks(np.arange(len(available)),[k.replace('_minus_',' − ').replace('_',' ') for k in available],fontsize=9)
    axes[1].invert_yaxis();axes[1].set_xlabel('Paired AP change; exact-antigen cluster bootstrap\n'+
        ('Four-comparison Bonferroni intervals' if args.interval=='family_four' else 'Unadjusted 95% intervals'))
    status='complete run grid' if not missing else 'PARTIAL run grid'
    fig.suptitle(f'Curated AsEP component experiment ({split}, {status}) — not full SurfBind',fontsize=11)
    fig.tight_layout();fig.savefig(prefix.with_suffix('.png'),dpi=180);plt.close(fig)
    print(json.dumps({v:{m:round(s[m]['mean'],4) for m in ['ap','auc','f1']} for v,s in summary.items()},indent=2))

if __name__=='__main__':main()
