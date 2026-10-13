"""Behavioral checks: invariance, conditioning, leakage, and actual optimization."""
import copy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from gnn_extensions.data import fps
from gnn_extensions.models import (GraphSurfaceDecoder,PatchGraphEncoder,PilotModel,
                                   load_upstream_encoder,local_edges)

torch.set_num_threads(2)


def surface(n,patches):
    pos=torch.randn(n,3)
    normal=F.normalize(torch.randn(n,3),dim=-1)
    return dict(pos=pos,normal=normal,x=torch.randn(n,25),patch_index=fps(pos,patches),y=torch.randint(0,2,(n,)).float())


@pytest.fixture
def sample():
    torch.manual_seed(101)
    return dict(id='synthetic',ag=surface(35,8),ab=surface(21,5))


@pytest.fixture
def encoder():
    root=Path(__file__).resolve().parents[1]
    return load_upstream_encoder(root/'tmp/reference-vqmae/src/models/surfformer_v1.py')


@pytest.mark.parametrize('variant',['baseline','capacity','graph_patch','dense_mlp','graph_decoder','combined'])
def test_conditioning_invariance_and_no_label_input(sample,encoder,variant):
    torch.manual_seed(11)
    model=PilotModel(encoder,variant).eval()
    output=model(sample)['fine']
    changed=copy.deepcopy(sample)
    changed['ag']['y']=1-changed['ag']['y']
    assert torch.equal(output,model(changed)['fine'])
    # Each partner gets an INDEPENDENT rigid transform; no shared docked frame.
    for side in ('ag','ab'):
        rotation,_=torch.linalg.qr(torch.randn(3,3))
        changed[side]['pos']=changed[side]['pos']@rotation+torch.randn(3)*20
        changed[side]['normal']=changed[side]['normal']@rotation
    assert torch.allclose(output,model(changed)['fine'],atol=2e-5,rtol=2e-5)
    changed=copy.deepcopy(sample)
    changed['ab']['x']=torch.randn_like(changed['ab']['x'])*3
    assert (output-model(changed)['fine']).abs().max()>1e-6
    loss=F.binary_cross_entropy_with_logits(output,sample['ag']['y'])
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.grad.abs().sum() for p in model.parameters() if p.grad is not None)>0


def test_patch_graph_permutation_and_rigid_invariance(sample):
    s=sample['ag'];x=torch.randn(len(s['pos']),16)
    model=PatchGraphEncoder(16).eval();expected=model(x,s['pos'],s['normal'])
    permutation=torch.randperm(len(x))
    actual=model(x[permutation],s['pos'][permutation],s['normal'][permutation])
    assert torch.allclose(expected[permutation],actual,atol=1e-6)


def test_decoder_permutation(sample):
    s=sample['ag'];idx=s['patch_index'];point_x=torch.randn(len(s['pos']),16);patch_x=torch.randn(len(idx),16)
    model=GraphSurfaceDecoder(16).eval()
    expected=model(patch_x,point_x,s['pos'][idx],s['pos'],s['normal'][idx],s['normal'])
    p=torch.randperm(len(idx));q=torch.randperm(len(point_x))
    actual=model(patch_x[p],point_x[q],s['pos'][idx][p],s['pos'][q],s['normal'][idx][p],s['normal'][q])
    assert torch.allclose(expected[q],actual,atol=1e-6)


def test_single_node_and_short_neighborhoods():
    assert local_edges(torch.zeros(1,3)).shape==(2,0)
    assert local_edges(torch.randn(3,3)).shape==(2,6)
    s=surface(1,1)
    model=GraphSurfaceDecoder(8)
    assert torch.isfinite(model(torch.randn(1,8),torch.randn(1,8),s['pos'],s['pos'],s['normal'],s['normal'])).all()


@pytest.mark.parametrize('variant',['graph_patch','graph_decoder','combined'])
@pytest.mark.parametrize('residual',[False,True])
def test_can_fit_one_example(sample,encoder,variant,residual):
    torch.manual_seed(42)
    model=PilotModel(encoder,variant,residual=residual)
    optimizer=torch.optim.Adam(model.parameters(),lr=.01)
    def objective():
        output=model(sample)
        return F.binary_cross_entropy_with_logits(output['coarse'],sample['ag']['y'][sample['ag']['patch_index']])+(
            F.binary_cross_entropy_with_logits(output['fine'],sample['ag']['y']) if model.decoder is not None else 0)
    initial=float(objective().detach())
    for _ in range(80):
        optimizer.zero_grad();loss=objective();loss.backward();optimizer.step()
    assert float(objective().detach())<initial*.5


def test_identity_gates_preserve_baseline_at_initialization(sample,encoder):
    torch.manual_seed(4)
    baseline=PilotModel(encoder,'baseline').eval()
    for variant in ['graph_patch','graph_decoder','combined']:
        model=PilotModel(encoder,variant,residual=True).eval()
        model.load_state_dict(baseline.state_dict(),strict=False)
        assert torch.allclose(baseline(sample)['fine'],model(sample)['fine'],atol=1e-6)


@pytest.mark.parametrize('patch_graph,dense_decoder',[(True,False),(False,True),(True,True)])
def test_upstream_adapter_contract_and_batch_isolation(encoder,patch_graph,dense_decoder):
    from types import SimpleNamespace
    from torch import nn
    from torch_geometric.utils import to_dense_batch
    from gnn_extensions.integration import SurfFormerGNNAdapter

    class FeatureEncoder(nn.Module):
        def __init__(self):
            super().__init__();self.linear=nn.Linear(25,16)
        def forward(self,s):return self.linear(s['restypes'])

    class FakeUpstream(nn.Module):
        """Only tensor-contract stand-in; this does not test CUDA/dMaSIF."""
        def __init__(self):
            super().__init__();self.cfg=SimpleNamespace(masif=SimpleNamespace(hidden_dims=16,resolution='residue'))
            self.surface_encoder=FeatureEncoder();self.block=encoder(16,16,4,0.,partner='surface')
            self.classifier=nn.Sequential(nn.Linear(16,1),nn.Sigmoid())
        def point_forward(self,s):
            x=self.surface_encoder(s);selected=[]
            for b in s['batch'].unique():selected.append(torch.where(s['batch']==b)[0][::2])
            index=torch.cat(selected)
            patch,mask=to_dense_batch(x[index],s['batch'][index]);centers,_=to_dense_batch(s['xyz'][index],s['batch'][index])
            dense,_=to_dense_batch(s['xyz'],s['batch'])
            return patch,index,centers,mask,dense,None
        def patch_forward(self,x,pos,patch_feat_,patch_mask,patch_mask_):
            return self.block(x,patch_feat_,torch.cdist(pos,pos),patch_mask,patch_mask_)

    def batch_for(sizes):
        result={}
        for partner in ['receptor','ligand']:
            xyz=torch.randn(sum(sizes),3);features=torch.randn(sum(sizes),25)
            index=torch.repeat_interleave(torch.arange(len(sizes)),torch.tensor(sizes))
            result.update({f'xyz_{partner}':xyz,f'normals_{partner}':F.normalize(xyz,dim=-1),
                           f'xyz_{partner}_batch':index,f'resxyz_{partner}':xyz,
                           f'restypes_{partner}':features,f'resxyz_{partner}_batch':index})
        result['intf_receptor']=torch.randint(0,2,(sum(sizes),)).float()
        return result
    torch.manual_seed(19)
    model=SurfFormerGNNAdapter(FakeUpstream(),patch_graph,dense_decoder).eval()
    batch=batch_for([7,11]);loss,output=model(batch)
    assert output['ep_pred'].shape==(18,)
    assert torch.isfinite(loss['ep'])
    single={}
    for k,v in batch.items():
        single[k]=v[:7]
    _,alone=model(single)
    assert torch.allclose(alone['ep_pred'],output['ep_pred'][:7],atol=1e-6)
    loss['ep'].backward()
    assert model.base.surface_encoder.linear.weight.grad.abs().sum()>0
    assert len(model.base.surface_encoder._forward_hooks)==0
