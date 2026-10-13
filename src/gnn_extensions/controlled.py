"""Synthetic mechanism checks, explicitly NOT biological performance estimates.

Task 1: a node label depends on the chemistry of its geometric neighbors.
Task 2: adjacent points with different chemistry need different labels, even when
they share a coarse patch. Binder identity selects one of two chemistry channels.
The known label functions isolate the proposed limitations; real proteins need
far richer representations and these tasks cannot establish novelty or utility.
"""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import fps
from .experiment import evaluate,select_threshold,summarize
from .models import PilotModel,load_upstream_encoder


class ControlledModel(PilotModel):
    def __init__(self,encoder,variant,task):
        super().__init__(encoder,variant,dim=24,residual=False)
        self.task=task

    def encode(self,s):
        # Task 1 uses individual points as patches to isolate patch graph learning.
        if self.task!='neighborhood':
            return super().encode(s)
        x=self.point_encoder(s['x']);idx=s['patch_index']
        patch=x[idx];pos=s['pos'][idx];normal=s['normal'][idx]
        if self.patch_graph is not None:patch=self.patch_graph(patch,pos,normal)
        if self.capacity is not None:patch=patch+self.capacity(patch)
        return x,patch,pos,normal


def generate(seed,count,task):
    rng=np.random.default_rng(seed);samples=[]
    for i in range(count):
        p=rng.normal(size=(64,3));p/=np.linalg.norm(p,axis=1,keepdims=True)
        p*=10
        pos=torch.tensor(p,dtype=torch.float32)
        signal=torch.tensor(rng.binomial(1,.35,size=(64,2)),dtype=torch.float32)
        x=torch.tensor(rng.normal(0,.05,size=(64,25)),dtype=torch.float32);x[:,:2]=signal
        binder=int(rng.integers(2))
        if task in ('neighborhood','fine_context'):
            distance=torch.cdist(pos,pos);distance.fill_diagonal_(float('inf'))
            neighbors=distance.topk(6,largest=False).indices
            y=(signal[neighbors,binder].sum(-1)>=3).float()
        else:
            y=signal[:,binder]
        abpos=torch.tensor(rng.normal(size=(8,3)),dtype=torch.float32)
        abx=torch.zeros(8,25);abx[:,binder]=1
        ag=dict(pos=pos,normal=F.normalize(pos,dim=-1),x=x,y=y,
                patch_index=torch.arange(64) if task=='neighborhood' else fps(pos,12),
                eval_nearest=torch.arange(64),eval_y=y)
        ab=dict(pos=abpos,normal=F.normalize(abpos,dim=-1),x=abx,patch_index=torch.arange(8))
        if y.sum()==0 or y.sum()==len(y):continue
        samples.append(dict(id=f'{seed}-{i}',ag=ag,ab=ab))
    return samples


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tasks',nargs='+',default=['neighborhood','fine_resolution'])
    parser.add_argument('--output',default='results/controlled.json')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2];torch.set_num_threads(2)
    encoder=load_upstream_encoder(root/'tmp/reference-vqmae/src/models/surfformer_v1.py')
    result={'scope':'synthetic mechanism checks, not epitope prediction scores',
            'epochs':25,'split_counts':{'train':48,'val':16,'test':24},'tasks':{}}
    for task in args.tasks:
        variants=['baseline','capacity','graph_patch'] if task=='neighborhood' else ['baseline','dense_mlp','graph_decoder']
        train=generate(101,48,task);val=generate(202,16,task);test=generate(303,24,task)
        runs=[]
        for seed in [7,17,27]:
            for variant in variants:
                random.seed(seed);torch.manual_seed(seed)
                model=ControlledModel(encoder,variant,task)
                torch.manual_seed(seed);common=ControlledModel(encoder,'baseline',task)
                state=model.state_dict()
                for k,v in common.state_dict().items():state[k]=v
                model.load_state_dict(state)
                optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0005)
                best_score=-1
                for epoch in range(25):
                    model.train();order=list(train);random.shuffle(order)
                    for s in order:
                        output=model(s)
                        loss=F.binary_cross_entropy_with_logits(output['coarse'],s['ag']['y'][s['ag']['patch_index']])
                        if model.decoder is not None:loss=loss+F.binary_cross_entropy_with_logits(output['fine'],s['ag']['y'])
                        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
                    if (epoch+1)%5==0:
                        score=evaluate(model,val)['ap']
                        if score>best_score:best_score=score;best=copy.deepcopy(model.state_dict());best_epoch=epoch+1
                model.load_state_dict(best);threshold=select_threshold(model,val)
                runs.append(dict(seed=seed,variant=variant,params=sum(p.numel() for p in model.parameters()),seconds=0,
                                 best_epoch=best_epoch,val_ap=best_score,test=evaluate(model,test,threshold)))
                print(task,variant,seed,'val',round(best_score,3),'test',round(runs[-1]['test']['ap'],3),flush=True)
                result['tasks'][task]=dict(runs=runs,summary=summarize(runs))
                (root/args.output).write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
