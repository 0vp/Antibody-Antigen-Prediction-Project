"""Paired multi-seed pilot with group holdout and validation-only model selection."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from Bio.Align import PairwiseAligner
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score
from torch.nn import functional as F

from .models import PilotModel,load_upstream_encoder


def cluster_sequences(samples,threshold=.3):
    """Connected components at >=30% identity over full global alignment length.

    This simple small-pilot grouping is NOT MMseqs2 or the paper's split. Alignment
    similarity is computed only from antigen sequences, never from task labels.
    """
    aligner=PairwiseAligner(mode='global',match_score=1,mismatch_score=-1,
                          open_gap_score=-2,extend_gap_score=-.5)
    parent=list(range(len(samples)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i in range(len(samples)):
        for j in range(i):
            a,b=samples[i]['ag']['sequence'],samples[j]['ag']['sequence']
            alignment=aligner.align(a,b)[0]
            matches=alignment.counts().identities
            if matches/alignment.shape[1]>=threshold:
                parent[find(i)]=find(j)
    return [find(i) for i in range(len(samples))]


def make_split(samples):
    labels=cluster_sequences(samples)
    groups=sorted(set(labels))
    rng=np.random.default_rng(2023)
    rng.shuffle(groups)
    ntest=max(2,round(len(groups)*.2)); nval=max(2,round(len(groups)*.2))
    test,val=set(groups[:ntest]),set(groups[ntest:ntest+nval])
    split={'train':[],'val':[],'test':[]}
    for s,g in zip(samples,labels):
        split['test' if g in test else 'val' if g in val else 'train'].append(s['id'])
    if min(map(len,split.values()))<2:
        raise ValueError('too few sequence groups for meaningful train/val/test pilot')
    return split,{s['id']:g for s,g in zip(samples,labels)}


@torch.no_grad()
def evaluate(model,samples,threshold=.5):
    model.eval()
    rows=[]
    for sample in samples:
        prob=model(sample)['fine'].sigmoid()[sample['ag']['eval_nearest']].numpy()
        truth=sample['ag']['eval_y'].numpy()
        rows.append(dict(id=sample['id'],ap=float(average_precision_score(truth,prob)),
                         auc=float(roc_auc_score(truth,prob)),f1=float(f1_score(truth,prob>=threshold,zero_division=0)),
                         prevalence=float(truth.mean()),y=truth.tolist(),p=prob.tolist()))
    return dict(ap=float(np.mean([r['ap'] for r in rows])),auc=float(np.mean([r['auc'] for r in rows])),
                f1=float(np.mean([r['f1'] for r in rows])),per_complex=rows)


def select_threshold(model,samples):
    pred=evaluate(model,samples)
    candidates=np.linspace(.05,.95,37)
    scores=[np.mean([f1_score(r['y'],np.asarray(r['p'])>=t,zero_division=0) for r in pred['per_complex']]) for t in candidates]
    return float(candidates[np.argmax(scores)])


def train(encoder,variant,seed,train_samples,val_samples,epochs,dim=32,residual=False):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model=PilotModel(encoder,variant,dim,residual=residual)
    # Give every ablation the SAME initial shared encoder/attention/classifier.
    # Adding a graph must not silently change common initialization via RNG order.
    if residual:
        torch.manual_seed(seed)
        common=PilotModel(encoder,'baseline',dim)
        shared=model.state_dict()
        for name,value in common.state_dict().items():
            if name in shared and shared[name].shape==value.shape:
                shared[name]=value
        model.load_state_dict(shared)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    best_score=-1;best=None;history=[]
    start=time.perf_counter()
    for epoch in range(epochs):
        model.train(); order=list(train_samples);random.shuffle(order); losses=[]
        for sample in order:
            output=model(sample)
            labels=sample['ag']['y'][sample['ag']['patch_index']]
            loss=F.binary_cross_entropy_with_logits(output['coarse'],labels)
            if model.decoder is not None:
                loss=loss+F.binary_cross_entropy_with_logits(output['fine'],sample['ag']['y'])
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite loss')
            optimizer.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step();losses.append(float(loss.detach()))
        if (epoch+1)%5==0 or epoch==0:
            score=evaluate(model,val_samples)['ap']
            history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),val_ap=score))
            if score>best_score:
                best_score=score;best=copy.deepcopy(model.state_dict());best_epoch=epoch+1
    model.load_state_dict(best)
    return model,dict(seed=seed,variant=variant,params=sum(p.numel() for p in model.parameters()),
                      best_epoch=best_epoch,val_ap=best_score,seconds=time.perf_counter()-start,history=history)


def summarize(runs):
    output={}
    for variant in sorted(set(r['variant'] for r in runs)):
        selected=[r for r in runs if r['variant']==variant]
        output[variant]={metric:dict(mean=float(np.mean([r['test'][metric] for r in selected])),
                                    std=float(np.std([r['test'][metric] for r in selected],ddof=1)) if len(selected)>1 else None)
                         for metric in ['ap','auc','f1']}
        output[variant]['params']=selected[0]['params']
        output[variant]['mean_seconds']=float(np.mean([r['seconds'] for r in selected]))
    return output


def paired_intervals(runs,groups):
    """Cluster bootstrap mean seed-averaged paired AP differences, descriptive only."""
    by_variant={}
    for variant in sorted(set(r['variant'] for r in runs)):
        rows={}
        for r in runs:
            if r['variant']==variant:
                for row in r['test']['per_complex']:
                    rows.setdefault(row['id'],[]).append(row['ap'])
        by_variant[variant]={k:np.mean(v) for k,v in rows.items()}
    result={}
    comparisons=[(v,'baseline') for v in by_variant if v!='baseline']
    if 'graph_decoder' in by_variant and 'dense_mlp' in by_variant:
        comparisons.append(('graph_decoder','dense_mlp'))
    if 'graph_patch' in by_variant and 'capacity' in by_variant:
        comparisons.append(('graph_patch','capacity'))
    for variant,reference in comparisons:
        if reference not in by_variant: continue
        clustered={}
        for key,value in by_variant[variant].items():
            clustered.setdefault(groups[key],[]).append(value-by_variant[reference][key])
        keys=list(clustered);rng=np.random.default_rng(900)
        # Resample groups; retain all complexes in each sampled group.
        draws=[np.mean(sum([clustered[keys[i]] for i in rng.integers(len(keys),size=len(keys))],[])) for _ in range(2000)]
        result[f'{variant}_minus_{reference}']=dict(delta=float(np.mean([x for values in clustered.values() for x in values])),
                                                   ci95=np.quantile(draws,[.025,.975]).tolist(),groups=len(keys))
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--seeds',type=int,nargs='+',default=[7,17,27])
    parser.add_argument('--variants',nargs='+',default=['baseline','capacity','graph_patch','dense_mlp','graph_decoder','combined'])
    parser.add_argument('--output',default='results/pilot.json')
    parser.add_argument('--upstream',default='tmp/reference-vqmae')
    parser.add_argument('--residual',action='store_true',help='iteration 2: identity gates and matched common initialization')
    parser.add_argument('--checkpoint-dir',default='results/checkpoints')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2];torch.set_num_threads(2)
    samples=torch.load(root/'data/processed/pilot.pt',weights_only=False)
    split,groups=make_split(samples)
    sets={name:[s for s in samples if s['id'] in ids] for name,ids in split.items()}
    source=root/args.upstream/'src/models/surfformer_v1.py'
    encoder=load_upstream_encoder(source)
    commit=subprocess.check_output(['git','-C',str(root/args.upstream),'rev-parse','HEAD'],text=True).strip()
    result=dict(protocol='small real-PDB component pilot; not SurfBind reproduction',
                config=vars(args),split=split,sequence_groups=groups,
                upstream=dict(url='https://github.com/smiles724/VQMAE',commit=commit,
                              source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()),runs=[])
    print('split', {k:len(v) for k,v in split.items()},'groups',len(set(groups.values())),flush=True)
    for seed in args.seeds:
        for variant in args.variants:
            model,run=train(encoder,variant,seed,sets['train'],sets['val'],args.epochs,residual=args.residual)
            threshold=select_threshold(model,sets['val'])
            run['threshold']=threshold;run['test']=evaluate(model,sets['test'],threshold)
            run['train']=evaluate(model,sets['train'],threshold)
            # Binder-swap diagnostic: changes in outputs, not accuracy evidence.
            model.eval()
            with torch.no_grad():
                s=sets['test'][0];swapped=dict(s,ab=sets['test'][1]['ab'])
                run['antibody_swap_mae']=float((model(s)['fine'].sigmoid()-model(swapped)['fine'].sigmoid()).abs().mean())
            checkpoint=root/args.checkpoint_dir/f'{variant}-{seed}.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True)
            torch.save(model.state_dict(),checkpoint)
            result['runs'].append(run)
            result['summary']=summarize(result['runs'])
            result['paired_ap']=paired_intervals(result['runs'],groups)
            (root/args.output).write_text(json.dumps(result,indent=2))
            print(variant,seed,'val',round(run['val_ap'],4),'test',round(run['test']['ap'],4),
                  'F1',round(run['test']['f1'],4),'seconds',round(run['seconds'],1),flush=True)


if __name__=='__main__':main()
