"""Measure what the smoke run actually verifies; no arbitrary composite score."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from .experiment import make_split
from .models import PilotModel,load_upstream_encoder


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='results/pilot.json')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2];torch.set_num_threads(2)
    result=json.loads((root/args.run).read_text())
    samples=torch.load(root/'data/processed/pilot.pt',weights_only=False)
    test=[s for s in samples if s['id'] in result['split']['test']]
    encoder=load_upstream_encoder(root/'tmp/reference-vqmae/src/models/surfformer_v1.py')
    report={'evaluation':'diagnostics on fixed pilot test set; not independent validation',
            'decoder_information_loss':[], 'model_checks':[]}
    rng=np.random.default_rng(630)
    random_ap=[np.mean([average_precision_score(s['ag']['eval_y'],rng.random(len(s['ag']['eval_y']))) for s in test]) for _ in range(200)]
    report['constant_score_ap']=float(np.mean([s['ag']['eval_y'].mean() for s in test]))
    report['random_ranking_ap_mean']=float(np.mean(random_ap))
    report['random_ranking_ap_std']=float(np.std(random_ap,ddof=1))
    for sample in test:
        s=sample['ag'];near=torch.cdist(s['pos'],s['pos'][s['patch_index']]).argmin(-1)
        # Oracle score: mean label in each Voronoi patch. It uses test labels ONLY
        # to quantify representational loss, never as a model input or checkpoint.
        mean=torch.stack([s['y'][near==i].mean() for i in range(len(s['patch_index']))])
        reconstructed=mean[near]
        boundary_mixed=sum(float(0<mean[i]<1) for i in range(len(mean)))
        report['decoder_information_loss'].append(dict(id=sample['id'],mixed_patch_fraction=boundary_mixed/len(mean),
            oracle_nearest_patch_ap=float(average_precision_score(s['eval_y'],reconstructed[s['eval_nearest']])),
            prevalence=float(s['eval_y'].mean())))
    generator=torch.Generator().manual_seed(150)
    for run in result['runs']:
        model=PilotModel(encoder,run['variant'],residual=result['config'].get('residual',False))
        model.load_state_dict(torch.load(root/result['config'].get('checkpoint_dir','results/checkpoints')/f"{run['variant']}-{run['seed']}.pt",weights_only=True));model.eval()
        errors=[];permutation_errors=[];swap_errors=[]
        with torch.no_grad():
            for i,sample in enumerate(test):
                expected=model(sample)['fine'].sigmoid()
                transformed=copy.deepcopy(sample)
                for side in ['ag','ab']:
                    q,_=torch.linalg.qr(torch.randn(3,3,generator=generator))
                    transformed[side]['pos']=sample[side]['pos']@q+torch.randn(3,generator=generator)*10
                    transformed[side]['normal']=sample[side]['normal']@q
                errors.append(float((model(transformed)['fine'].sigmoid()-expected).abs().max()))
                permuted=copy.deepcopy(sample);inverse=None
                for side in ['ag','ab']:
                    surf=permuted[side];permutation=torch.randperm(len(surf['pos']),generator=generator);inv=permutation.argsort()
                    for key in ['pos','normal','x','y','residue']:
                        if key in surf: surf[key]=surf[key][permutation]
                    surf['patch_index']=inv[surf['patch_index']]
                    if side=='ag':inverse=inv
                permutation_errors.append(float((model(permuted)['fine'].sigmoid()[inverse]-expected).abs().max()))
                swapped=dict(sample,ab=test[(i+1)%len(test)]['ab'])
                swap_errors.append(float((model(swapped)['fine'].sigmoid()-expected).abs().mean()))
        report['model_checks'].append(dict(variant=run['variant'],seed=run['seed'],
            max_rigid_transform_error=max(errors),max_permutation_error=max(permutation_errors),
            mean_antibody_swap_change=float(np.mean(swap_errors))))
    (root/'results/diagnostics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='decoder_information_loss'},indent=2))


if __name__=='__main__':main()
