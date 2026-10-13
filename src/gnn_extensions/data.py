"""Small public-PDB pilot, with approximate solvent-accessible surface sampling.

Coordinates from the complex are used ONLY to construct training labels. Features
and graphs use each partner independently; no cross-partner distance is an input.
This deliberately does not claim to reproduce dMaSIF's SDF surface generation.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import requests
import torch
from Bio.PDB import PDBParser, parse_pdb_header
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree

AA = 'ACDEFGHIKLMNPQRSTVWY'
# Candidate list fixed before training. Failed/unsuitable entries are recorded.
PDB_IDS = '''1mlc 1n8z 1ahw 1bgx 1jrh 1fbi 1vfb 1wej 1dqj 1e6j
1egj 1fj1 1jps 1nca 1osp 1qfu 1rzj 1tqb 1uj3 1w72 1yyl 2hfg
2i25 2ny7 2r29 2vxt 2w9e 3b2u 3d85 3eo9 3g6d 3h42 3hfm
3l5w 3mxw 3n85 3nps 3p0y 3rhw 3rvv 3s35 3u7y 4d9q 4g6a
4h88 4hpo 4jpv 4k3j 4k24 4lu5 4m5z 4o58 4qci 4qnp 4r8w
4wht 5c7x 5e94 5i18 5mes 5tzu 5u68 5wuv 6b0s 6mhr 6mi2
7rew 7ubs 7ua2 7duo 8byu'''.split()


def fps(pos: torch.Tensor, count: int) -> torch.Tensor:
    """Deterministic, distance-only FPS; start farthest from centroid.

    Unique distances assumed for exact permutation equivariance. Ties are tested
    separately and do not change the geometric invariance claim for fixed indices.
    """
    count = min(count, len(pos))
    current = ((pos - pos.mean(0)) ** 2).sum(-1).argmax()
    distances = torch.full((len(pos),), float('inf'), device=pos.device)
    selected = []
    for _ in range(count):
        selected.append(current)
        distances = torch.minimum(distances, ((pos - pos[current]) ** 2).sum(-1))
        current = distances.argmax()
    return torch.stack(selected)


def residues(chain):
    return [r for r in chain if r.id[0] == ' ' and 'CA' in r and r.resname in
            {'ALA','CYS','ASP','GLU','PHE','GLY','HIS','ILE','LYS','LEU',
             'MET','ASN','PRO','GLN','ARG','SER','THR','VAL','TRP','TYR'}]


def atoms_for(res):
    xyz, owner = [], []
    for i, r in enumerate(res):
        for a in r:
            if a.element not in ('H', 'D'):
                xyz.append(a.coord)
                owner.append(i)
    return np.asarray(xyz, dtype=np.float64), np.asarray(owner)


def sample_surface(res, count, rng):
    """Sample union-of-equal-radius spheres (3.1 A), then remove interior points.

    Approximation: uniform atom radius, sparse angular sampling, Euclidean rather
    than geodesic neighborhoods. These limitations apply equally to all variants.
    """
    atoms, owner = atoms_for(res)
    direction = rng.normal(size=(len(atoms), 18, 3))
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    candidates = (atoms[:, None] + 3.1 * direction).reshape(-1, 3)
    normals = direction.reshape(-1, 3)
    index = np.repeat(np.arange(len(atoms)), 18)
    distance = cKDTree(atoms).query(candidates)[0]
    visible = distance >= 3.1 - 1e-5
    candidates, normals, index = candidates[visible], normals[visible], index[visible]
    # Bound FPS cost without choosing candidates using labels.
    if len(candidates) > 4000:
        subset = rng.choice(len(candidates), 4000, replace=False)
        candidates, normals, index = candidates[subset], normals[subset], index[subset]
    chosen = fps(torch.tensor(candidates, dtype=torch.float32), count).numpy()
    pos, normals, index = candidates[chosen], normals[chosen], index[chosen]
    rid = owner[index]
    chem = np.eye(21)[[AA.find(seq1(res[i].resname)) if seq1(res[i].resname) in AA else 20 for i in rid]]
    d = cKDTree(pos).query(pos, k=min(9, len(pos)))[0][:, 1:]
    geom = np.stack([d.mean(1), d.std(1), d.min(1), d.max(1)], axis=1) / 10
    return dict(pos=torch.tensor(pos - pos.mean(0), dtype=torch.float32),
                normal=torch.tensor(normals, dtype=torch.float32),
                x=torch.tensor(np.concatenate([chem, geom], axis=1), dtype=torch.float32),
                residue=torch.tensor(rid), raw_pos=pos, sequence=''.join(seq1(r.resname) for r in res))


def parse_complex(text, pdb):
    """Use PDB COMPND annotations, choosing an antigen and nearest Fab copy.

    Heuristic selection is recorded in the manifest, not treated as SAbDab curation.
    All alternative antigen entities/copies are considered without training scores.
    """
    compounds = parse_pdb_header(io.StringIO(text))['compound']
    structure = PDBParser(QUIET=True).get_structure(pdb, io.StringIO(text))[0]
    ab_groups, ag_chains = [], []
    ab_words = ['antibody', 'immunoglobulin', 'fab', 'igg', 'heavy chain', 'light chain', 'fv fragment', 'nanobody']
    for c in compounds.values():
        chains = [s.strip().upper() for s in c.get('chain', '').split(',')]
        chains = [s for s in chains if s in structure and len(residues(structure[s])) >= 10]
        if not chains:
            continue
        if any(w in c.get('molecule', '').lower() for w in ab_words):
            ab_groups.append(chains)
        else:
            ag_chains.extend(chains)
    if not ab_groups or not ag_chains:
        raise ValueError('COMPND does not identify both protein antigen and antibody')
    choices = []
    for chain in ag_chains:
        ag_res = residues(structure[chain])
        if not 40 <= len(ag_res) <= 900:
            continue
        ag_atoms, owners = atoms_for(ag_res)
        tree = cKDTree(ag_atoms)
        ab_selected = []
        for group in ab_groups:
            ab_selected.append(min(group, key=lambda ch: tree.query(atoms_for(residues(structure[ch]))[0])[0].min()))
        ab_res = sum([residues(structure[ch]) for ch in ab_selected], [])
        ab_atoms, _ = atoms_for(ab_res)
        dist = cKDTree(ab_atoms).query(ag_atoms)[0]
        labels = np.zeros(len(ag_res), dtype=np.float32)
        np.maximum.at(labels, owners, (dist < 4.0).astype(np.float32))
        if 4 <= labels.sum() <= len(labels) * .65:
            choices.append((int(labels.sum()), chain, ab_selected, ag_res, ab_res, labels))
    if not choices:
        raise ValueError('no antigen chain with 4 A heavy-atom interface meeting size checks')
    _, chain, ab_chains, ag_res, ab_res, labels = max(choices, key=lambda v: v[0])
    return chain, ab_chains, ag_res, ab_res, labels


def prepare(root: Path, limit=48):
    raw, processed = root/'data/raw', root/'data/processed'
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    samples, manifest, rejected = [], [], []
    for pdb in PDB_IDS:
        if len(samples) >= limit:
            break
        try:
            path = raw/f'{pdb}.pdb'
            if not path.exists():
                response = requests.get(f'https://files.rcsb.org/download/{pdb.upper()}.pdb', timeout=30)
                response.raise_for_status()
                path.write_text(response.text, encoding='utf8')
            text = path.read_text(encoding='utf8')
            chain, ab_chains, ag_res, ab_res, labels = parse_complex(text, pdb)
            rng = np.random.default_rng(int(pdb, 36))
            ag = sample_surface(ag_res, 256, rng)
            ab = sample_surface(ab_res, 128, rng)
            ag['y'] = torch.tensor(labels[ag['residue'].numpy()])
            # Evaluate one score per sampled exposed residue, not duplicate points.
            exposed = sorted(set(ag['residue'].tolist()))
            ag['eval_ids'] = torch.tensor(exposed)
            ca = np.array([ag_res[i]['CA'].coord for i in exposed])
            ag['eval_nearest'] = torch.tensor(cKDTree(ag['raw_pos']).query(ca)[1])
            ag['eval_y'] = torch.tensor(labels[exposed])
            if ag['eval_y'].sum() < 2 or ag['eval_y'].sum() >= len(exposed)-2:
                raise ValueError('sampled exposed residues lack enough positive/negative labels')
            del ag['raw_pos'], ab['raw_pos']
            ag['patch_index'] = fps(ag['pos'], 32)
            ab['patch_index'] = fps(ab['pos'], 16)
            sample = dict(id=pdb, ag=ag, ab=ab)
            samples.append(sample)
            manifest.append(dict(pdb=pdb, antigen_chain=chain, antibody_chains=ab_chains,
                                 antigen_sequence=ag['sequence'], exposed_residues=len(exposed),
                                 positive_exposed_residues=int(ag['eval_y'].sum()),
                                 source=f'https://files.rcsb.org/download/{pdb.upper()}.pdb',
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            print('prepared', pdb, len(exposed), int(ag['eval_y'].sum()), flush=True)
        except Exception as error:
            rejected.append(dict(pdb=pdb, reason=str(error)))
            print('skipped', pdb, str(error), flush=True)
    torch.save(samples, processed/'pilot.pt')
    (root/'results').mkdir(exist_ok=True)
    (root/'results/data_manifest.json').write_text(json.dumps(dict(included=manifest, rejected=rejected), indent=2))
    return samples


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=48)
    args = parser.parse_args()
    torch.set_num_threads(2)
    prepare(Path(__file__).resolve().parents[2], args.limit)
