"""Curated AsEP component experiments; exploration never evaluates the test set.

This tests residue and surface components, NOT a full SurfBind reproduction.
Models receive only separately constructed partner graphs and PLM embeddings.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score,matthews_corrcoef
from .asep_models import AsepModel
from .ranking import smooth_ap_loss
from .asep_batch import forward_batch

ROOT=Path(__file__).resolve().parents[2]

def inputs(sample):
    return {k:v for k,v in sample.items() if k!='labels'}

@torch.no_grad()
def evaluate(model,samples,threshold=.5,details=True):
    model.eval();rows=[]
    for sample in samples:
        out=model(inputs(sample));p=out['node'].sigmoid().cpu().numpy();y=sample['labels']['y_g'].numpy()
        valid=len(np.unique(y))==2
        row=dict(id=sample['id'],ap=float(average_precision_score(y,p)) if y.sum() else None,
                 auc=float(roc_auc_score(y,p)) if valid else None,
                 f1=float(f1_score(y,p>=threshold,zero_division=0)),
                 mcc=float(matthews_corrcoef(y,p>=threshold)),prevalence=float(y.mean()))
        if details:row.update(y=y.tolist(),p=p.tolist())
        rows.append(row)
    return {**{k:float(np.mean([r[k] for r in rows if r[k] is not None])) for k in ['ap','auc','f1','mcc','prevalence']},'per_complex':rows}

def threshold_from_rows(rows):
    grid=np.linspace(.01,.8,80)
    curves=[]
    for row in rows:
        truth=np.asarray(row['y'],dtype=bool);pred=np.asarray(row['p'])[None,:]>=grid[:,None]
        numerator=2*np.sum(pred & truth[None,:],axis=1)
        denominator=pred.sum(axis=1)+truth.sum()
        curves.append(np.divide(numerator,denominator,out=np.zeros(len(grid)),where=denominator!=0))
    scores=np.stack(curves).mean(axis=0)
    return float(grid[np.argmax(scores)])

def objective(out,labels,variant,contact_weight=.25,dice_weight=.5,count_weight=.1,ranking_weight=1.,temperature=.2):
    node=F.binary_cross_entropy_with_logits(out['node'],labels['y_g'])
    if 'coarse' in out:
        node=node+F.binary_cross_entropy_with_logits(out['coarse'],labels['coarse_y_g'])
    if variant in ('contact_graph','contact_mlp','contact_paired','structured_graph'):
        target=torch.zeros_like(out['contact']);edge=labels['edge_index_bg'];target[edge[0],edge[1]]=1
        # Equal positive/negative mass, computed only from this TRAIN graph.
        positive=F.softplus(-out['contact'][target.bool()]).mean()
        negative=F.softplus(out['contact'][~target.bool()]).mean()
        node=node+contact_weight*.5*(positive+negative)
    if variant in ('dice_graph','dice_mlp','dice_paired','sparse_graph','structured_graph'):
        p=out['node'].sigmoid();y=labels['y_g']
        node=node+dice_weight*(1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1))
    if variant in ('sparse_graph','structured_graph'):
        # TRAIN target only; no true epitope count is supplied at inference.
        node=node+count_weight*(out['node'].sigmoid().sum()-labels['y_g'].sum()).abs()/labels['y_g'].sum().clamp_min(1)
    if variant.startswith('smoothap_'):
        node=node+ranking_weight*smooth_ap_loss(out['node'],labels['y_g'],temperature=temperature)
    return node

def train(variant,seed,sets,args):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if args.surface:
        from .asep_surface_models import SurfSurfaceModel
        from .models import load_upstream_encoder
        encoder=load_upstream_encoder(ROOT/args.upstream/'src/models/surfformer_v1.py')
        factory=lambda name:SurfSurfaceModel(encoder,name,dim=args.dim)
    else:
        factory=lambda name:AsepModel(name,dim=args.dim,features=args.features)
    model=factory(variant)
    # Every variant starts with exactly the same common projections/heads.
    torch.manual_seed(seed);common=factory('coupled_graph' if args.surface else 'paired_graph')
    state=model.state_dict()
    for k,v in common.state_dict().items():
        if k in state and state[k].shape==v.shape:state[k]=v
    model.load_state_dict(state)
    if args.surface and variant in ('graph_fusion','fusion_mlp'):
        torch.manual_seed(seed);fusion_reference=factory('graph_fusion')
        state=model.state_dict()
        for k,v in fusion_reference.state_dict().items():
            if k.startswith('fusion') and k in state and state[k].shape==v.shape:state[k]=v
        model.load_state_dict(state)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    best_score=-1.;best=None;history=[];start=time.perf_counter();best_epoch=0
    for epoch in range(1,args.epochs+1):
        model.train();order=list(sets['train']);random.shuffle(order);losses=[]
        if args.batched:
            # Random pools, locally sorted by size, bound attention padding cost.
            batches=[]
            for start_pool in range(0,len(order),args.batch_size*16):
                pool=sorted(order[start_pool:start_pool+args.batch_size*16],key=lambda s:len(s['x_g']))
                batches.extend([pool[i:i+args.batch_size] for i in range(0,len(pool),args.batch_size)])
            random.shuffle(batches)
            for batch in batches:
                opt.zero_grad()
                if args.surface:
                    from .asep_surface_batch import forward_surface_batch
                    outputs=forward_surface_batch(model,[inputs(s) for s in batch])
                else:
                    outputs=forward_batch(model,[inputs(s) for s in batch])
                terms=[objective(out,s['labels'],variant,args.contact_weight,args.dice_weight,args.count_weight,
                                 args.ranking_weight,args.temperature) for out,s in zip(outputs,batch)]
                loss=torch.stack(terms).mean()
                if not loss.isfinite():raise RuntimeError('nonfinite batched training loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
                losses.extend(float(term.detach()) for term in terms)
        else:
            opt.zero_grad()
            for i,s in enumerate(order):
                out=model(inputs(s));loss=objective(out,s['labels'],variant,args.contact_weight,args.dice_weight,args.count_weight,
                                                    args.ranking_weight,args.temperature)
                if not loss.isfinite():raise RuntimeError('nonfinite training loss')
                chunk_start=(i//args.batch_size)*args.batch_size
                chunk_size=min(args.batch_size,len(order)-chunk_start)
                (loss/chunk_size).backward();losses.append(float(loss.detach()))
                if (i+1)%args.batch_size==0 or i+1==len(order):
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();opt.zero_grad()
        if epoch==1 or epoch%args.eval_every==0 or epoch==args.epochs:
            val=evaluate(model,sets['val'],details=False)
            history.append(dict(epoch=epoch,loss=float(np.mean(losses)),val_ap=val['ap']))
            print(variant,seed,epoch,'loss',round(np.mean(losses),4),'val AP',round(val['ap'],4),flush=True)
            if val['ap']>best_score:
                best_score=val['ap'];best=copy.deepcopy(model.state_dict());best_epoch=epoch
    model.load_state_dict(best);val=evaluate(model,sets['val']);thr=threshold_from_rows(val['per_complex'])
    val=evaluate(model,sets['val'],thr,details=False)
    return model,dict(variant=variant,seed=seed,params=sum(p.numel() for p in model.parameters()),best_epoch=best_epoch,
                      seconds=time.perf_counter()-start,threshold=thr,val=val,history=history)

def paired(runs,metric='ap',split='test'):
    variants=sorted(set(r['variant'] for r in runs));means={}
    for v in variants:
        rows={}
        for r in runs:
            if r['variant']==v:
                for s in r[split]['per_complex']:
                    if s[metric] is not None:rows.setdefault(s['id'],[]).append(s[metric])
        means[v]={k:float(np.mean(x)) for k,x in rows.items()}
    result={}
    for v in variants:
        for base in ['node_mlp','attention_graph','node_graph','paired_capacity','shuffled_graph',
                     'baseline','fusion_mlp','graph_fusion','coupled_capacity']:
            if base==v or base not in means:continue
            keys=sorted(means[v].keys() & means[base].keys())
            if not keys:continue
            # Exact antigen SEQRES groups merge repeated proteins across PDBs.
            # These groups do not establish independence of homologous proteins.
            group_file=ROOT/'results/asep_sequence_groups.json'
            sequence_groups=json.loads(group_file.read_text())['groups'] if group_file.exists() else {}
            groups={}
            for key in keys:groups.setdefault(sequence_groups.get(key,key[:4].lower()),[]).append(means[v][key]-means[base][key])
            values=list(groups.values());rng=np.random.default_rng(1904)
            draws=[np.mean([x for i in rng.integers(len(values),size=len(values)) for x in values[i]]) for _ in range(5000)]
            result[f'{v}_minus_{base}']=dict(delta=float(np.mean([x for xs in values for x in xs])),
                                            ci95=np.quantile(draws,[.025,.975]).tolist(),
                                            ci95_family_four=np.quantile(draws,[.05/8,1-.05/8]).tolist(),
                                            antigen_sequence_clusters=len(values))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['explore','confirm'],default='explore')
    p.add_argument('--surface',action='store_true',help='curated approximate surfaces with author patch attention')
    p.add_argument('--upstream',default='tmp/reference-vqmae')
    p.add_argument('--protocol',default='results/asep_frozen_protocol.json')
    p.add_argument('--variants',nargs='+',default=['node_mlp','node_graph','contact_graph'])
    p.add_argument('--seeds',nargs='+',type=int,default=[7])
    p.add_argument('--seed-shard',type=int,default=None,
                   help='run just this index of the frozen seed list, for independent parallel workers')
    p.add_argument('--epochs',type=int,default=25);p.add_argument('--dim',type=int,default=64)
    p.add_argument('--features',choices=['plm','onehot'],default='plm')
    p.add_argument('--train-limit',type=int,default=0);p.add_argument('--val-limit',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--batched',action='store_true',help='disjoint PyG graphs, masked batched attention, size buckets')
    p.add_argument('--weight-decay',type=float,default=.001)
    p.add_argument('--contact-weight',type=float,default=.25);p.add_argument('--dice-weight',type=float,default=.5)
    p.add_argument('--count-weight',type=float,default=.1)
    p.add_argument('--ranking-weight',type=float,default=1.);p.add_argument('--temperature',type=float,default=.2)
    p.add_argument('--eval-every',type=int,default=2)
    p.add_argument('--output',default='results/asep_explore.json');p.add_argument('--checkpoint-dir',default='results/checkpoints/asep')
    args=p.parse_args();torch.set_num_threads(2)
    if args.seed_shard is not None and not 0<=args.seed_shard<len(args.seeds):
        raise ValueError('seed shard must index the supplied seed list')
    cache_path=ROOT/('data/processed/asep_surface.pt' if args.surface else 'data/processed/asep.pt')
    data=torch.load(cache_path,weights_only=False)
    if args.surface and args.features!='plm':raise ValueError('surface harness currently uses shared PLM features')
    byid={s['id']:s for s in data['samples']}
    # No test tensors are passed to train or validation selection.
    sets={k:[byid[i] for i in data['split'][k]] for k in ['train','val']}
    for k,limit in [('train',args.train_limit),('val',args.val_limit)]:
        if limit:
            order=np.random.default_rng(428).permutation(len(sets[k]))[:limit]
            sets[k]=[sets[k][i] for i in order]
    source_files=[Path(__file__),ROOT/'src/gnn_extensions/asep_models.py',ROOT/'src/gnn_extensions/asep_data.py',ROOT/'src/gnn_extensions/ranking.py',
                  ROOT/'src/gnn_extensions/asep_batch.py',ROOT/'src/gnn_extensions/models.py',
                  ROOT/'results/asep_prior_pilot_overlap.json',
                  ROOT/'results/asep_sequence_groups.json']
    if args.surface:
        source_files.extend([ROOT/'src/gnn_extensions'/name for name in
                            ['asep_surface_models.py','asep_surface_data.py','asep_surface_batch.py','residue_fusion.py']])
        source_files.append(ROOT/args.upstream/'src/models/surfformer_v1.py')
    result=dict(protocol=f'AsEP epitope-group {"approximate surface" if args.surface else "residue"} component benchmark; not SurfBind reproduction',config=vars(args),
                source=data.get('source'),split={k:[s['id'] for s in ss] for k,ss in sets.items()},
                hashes={f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files},runs=[])
    if args.surface:
        result.update(surface_source=data['surface_source'],surface_parameters=data['surface_parameters'])
    if args.phase=='confirm':
        protocol=ROOT/args.protocol
        if not protocol.exists():raise RuntimeError('freeze protocol before first test evaluation')
        frozen=json.loads(protocol.read_text())
        for name in ['variants','seeds','epochs','dim','features','train_limit','val_limit','batch_size','lr',
                     'weight_decay','eval_every','contact_weight','dice_weight','count_weight','ranking_weight','temperature','batched','surface']:
            if frozen[name]!=getattr(args,name):raise RuntimeError(f'configuration differs from frozen protocol: {name}')
        if args.seed_shard is not None and args.seed_shard not in frozen.get('seed_shards',[]):
            raise RuntimeError('seed shard was not declared in the frozen protocol')
        for file_name,digest in result['hashes'].items():
            if frozen['hashes'][file_name]!=digest:raise RuntimeError(f'code differs from frozen protocol: {file_name}')
        manifest_name='asep_surface_data_manifest.json' if args.surface else 'asep_data_manifest.json'
        manifest=json.loads((ROOT/'results'/manifest_name).read_text())
        if frozen['dataset_cache_sha256']!=manifest['cache_sha256']:raise RuntimeError('dataset manifest differs from frozen protocol')
        with cache_path.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=frozen['dataset_cache_sha256']:
                raise RuntimeError('dataset cache differs from frozen protocol')
        result['split']['test']=data['split']['test'];result['frozen_protocol_sha256']=hashlib.sha256(protocol.read_bytes()).hexdigest()
    outpath=ROOT/args.output;outpath.parent.mkdir(exist_ok=True)
    selected_seeds=args.seeds if args.seed_shard is None else [args.seeds[args.seed_shard]]
    for seed in selected_seeds:
        for variant in args.variants:
            model,run=train(variant,seed,sets,args)
            checkpoint=ROOT/args.checkpoint_dir/f'{variant}-{args.features}-{seed}.pt';checkpoint.parent.mkdir(parents=True,exist_ok=True)
            torch.save(model.state_dict(),checkpoint);run['checkpoint']=str(checkpoint.relative_to(ROOT))
            if args.phase=='confirm':
                test=[byid[i] for i in data['split']['test']]
                run['test']=evaluate(model,test,run['threshold'])
                sequence_groups=json.loads((ROOT/'results/asep_sequence_groups.json').read_text())['groups']
                seen={sequence_groups[s['id']] for s in sets['train']}
                unseen=[s for s in test if sequence_groups[s['id']] not in seen]
                run['test_unseen_exact_antigen']=evaluate(model,unseen,run['threshold'],details=False)
                prior_pdbs=set(json.loads((ROOT/'results/asep_prior_pilot_overlap.json').read_text())['prior_pdb_ids'])
                fresh=[s for s in test if s['id'][:4].lower() not in prior_pdbs]
                run['test_excluding_prior_pilot_PDBs']=evaluate(model,fresh,run['threshold'],details=False)
                with torch.no_grad():
                    changes=[];swapped_ap=[]
                    for i,s in enumerate(test):
                        swapped=inputs(s);other=test[(i+1)%len(test)]
                        swap_keys=['x_b','onehot_b','edge_index_b']
                        if args.surface:swap_keys+=['ab_surface','node_pos_b']
                        for key in swap_keys:swapped[key]=other[key]
                        original=model(inputs(s))['node'].sigmoid();swapped_prob=model(swapped)['node'].sigmoid()
                        changes.append(float((original-swapped_prob).abs().mean()))
                        swapped_ap.append(float(average_precision_score(s['labels']['y_g'].numpy(),swapped_prob.numpy())))
                    run['antibody_swap_mae']=float(np.mean(changes))
                    run['antibody_swap_ap']=float(np.mean(swapped_ap))
            result['runs'].append(run)
            result['paired_val_ap']=paired(result['runs'],split='val')
            if args.phase=='confirm':result['paired_test_ap']=paired(result['runs'])
            outpath.write_text(json.dumps(result,indent=2))
            print('completed',variant,seed,'val',round(run['val']['ap'],4),'seconds',round(run['seconds'],1),flush=True)

if __name__=='__main__':main()
