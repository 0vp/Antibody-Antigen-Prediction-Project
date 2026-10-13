"""Wrap an already constructed/loaded upstream SurfaceTransformerV2 model.

Usage (in the upstream environment, with this project's src on PYTHONPATH):
    base = get_model(cfg.model)
    base.load_state_dict(checkpoint['model'])
    model = SurfFormerGNNAdapter(base, patch_graph=True, dense_decoder=True)

This adapter is tested with the upstream tensor contract. End-to-end execution
still requires the upstream dMaSIF, PyMol, torch-cluster and CUDA dependencies.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .models import GraphSurfaceDecoder,PatchGraphEncoder


class SurfFormerGNNAdapter(nn.Module):
    """Retain pretrained surface encoder and attention; add independently ablatable graphs.

    Coarse predictions retain upstream's center-point supervision. Dense predictions
    consume the binder-conditioned patch features, unlike upstream V1's fine branch.
    Batch graphs are always separate; padding never enters a graph neighborhood.
    """
    def __init__(self,base,patch_graph=True,dense_decoder=True,fine_weight=1.,residual=True):
        super().__init__()
        self.base=base;self.fine_weight=fine_weight
        dim=base.cfg.masif.hidden_dims
        self.patch_graph=PatchGraphEncoder(dim,gated=residual) if patch_graph else None
        self.decoder=GraphSurfaceDecoder(dim) if dense_decoder else None
        self.decoder_gate=nn.Parameter(torch.zeros(())) if dense_decoder and residual else None

    def _surface(self,batch,partner):
        result={key:batch[f'{key}_{partner}'] for key in ['xyz','normals']}
        result['batch']=batch[f'xyz_{partner}_batch']
        if self.base.cfg.masif.resolution=='atom':
            result.update(atomxyz=batch[f'atomxyz_{partner}'],atomtypes=batch[f'atomtypes_{partner}'],
                          batch_atom=batch[f'atomxyz_{partner}_batch'])
        else:
            result.update(resxyz=batch[f'resxyz_{partner}'],restypes=batch[f'restypes_{partner}'],
                          batch_res=batch[f'resxyz_{partner}_batch'])
        return result

    def _encode(self,surface):
        # Capture full point embeddings already calculated by upstream point_forward.
        # The hook preserves autograd and is removed even if upstream raises.
        captured=[]
        handle=self.base.surface_encoder.register_forward_hook(lambda module,args,output:captured.append(output))
        try:
            patch_x,index,centers,mask,_,_=self.base.point_forward(surface)
        finally:
            handle.remove()
        if len(captured)!=1:
            raise RuntimeError('upstream point_forward must call surface_encoder exactly once')
        point_x=captured[0]
        if self.patch_graph is not None:
            updated=[]
            for b in range(len(patch_x)):
                valid=mask[b];pos=surface['xyz'][surface['batch']==b]
                normals=surface['normals'][surface['batch']==b]
                near=torch.cdist(centers[b,valid],pos).argmin(-1)
                graph_x=self.patch_graph(patch_x[b,valid],centers[b,valid],normals[near])
                padded=patch_x[b].clone();padded[valid]=graph_x;updated.append(padded)
            patch_x=torch.stack(updated)
        return point_x,patch_x,index,centers,mask

    def forward(self,batch):
        receptor=self._surface(batch,'receptor');ligand=self._surface(batch,'ligand')
        point_x,patch_x,index,centers,mask=self._encode(receptor)
        _,partner_x,_,_,partner_mask=self._encode(ligand)
        patch_x=self.base.patch_forward(patch_x,centers,patch_feat_=partner_x,
                                        patch_mask=mask[:,None,None],patch_mask_=partner_mask[:,None,None])
        coarse=self.base.classifier(patch_x).squeeze(-1)[mask]
        coarse_y=batch['intf_receptor'][index].float()
        loss=F.binary_cross_entropy(coarse,coarse_y)
        fine=coarse.new_empty(len(point_x))
        for b in range(len(patch_x)):
            points=receptor['batch']==b;valid=mask[b]
            pos=receptor['xyz'][points];normals=receptor['normals'][points]
            patch_pos=centers[b,valid]
            if self.decoder is not None:
                patch_normals=normals[torch.cdist(patch_pos,pos).argmin(-1)]
                logits=self.decoder(patch_x[b,valid],point_x[points],patch_pos,pos,patch_normals,normals)
                if self.decoder_gate is not None:
                    nearest=torch.cdist(pos,patch_pos).argmin(-1)
                    coarse_prob=self.base.classifier(patch_x[b,valid]).squeeze(-1)[nearest]
                    logits=torch.logit(coarse_prob.clamp(1e-6,1-1e-6))+self.decoder_gate.tanh()*logits
                fine[points]=logits.sigmoid()
            else:
                fine[points]=self.base.classifier(patch_x[b,valid]).squeeze(-1)[torch.cdist(pos,patch_pos).argmin(-1)]
        if self.decoder is not None:
            loss=loss+self.fine_weight*F.binary_cross_entropy(fine,batch['intf_receptor'].float())
        return {'ep':loss},{'ep_pred':fine,'ep_pred_coarse':coarse,'ep_true_coarse':coarse_y,
                           'batch_idx':receptor['batch'][index],'patch_xyz_coarse':centers[mask],
                           'ep_true':batch['intf_receptor']}
