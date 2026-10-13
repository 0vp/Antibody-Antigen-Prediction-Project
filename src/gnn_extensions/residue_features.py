"""Residue-context features for the *approximate* 48-complex surface pilot.

This is an auxiliary dataset, not a replacement for curated SAbDab/AsEP data or a
full SurfBind reproduction. All features are computed from each partner alone.
Complex coordinates enter only direct heavy-atom contact labels. Antigen labels
are never used to construct node features, edges, SASA, or ESM embeddings.

The original surface tensors and original exposed-residue evaluation IDs remain
unchanged. New ``ag_res``/``ab_res`` records contain full observed residue graphs,
invariant scalar features, frozen ESM2-8M embeddings, and surface-owner mappings.
This supports matched graph/MLP and pretrained/nonpretrained feature controls.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import Chain, Model, PDBParser, Structure, parse_pdb_header
from Bio.PDB.SASA import ShrakeRupley
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree

from .data import AA, atoms_for, parse_complex, residues, sample_surface


# Kyte-Doolittle hydropathy and Tien et al. theoretical maximum ASA (A^2).
# RSA is computed on the isolated partner and clipped at 1.5, because observed
# termini and conformations can exceed the reference maximum.
HYDROPATHY = dict(zip(AA, [1.8, 2.5, -3.5, -3.5, 2.8, -.4, -3.2, 4.5,
                         -3.9, 3.8, 1.9, -3.5, -1.6, -3.5, -4.5, -.8,
                         -.7, 4.2, -.9, -1.3]))
MAX_ASA = dict(zip(AA, [129, 167, 193, 223, 240, 104, 224, 197, 236, 201,
                      224, 195, 159, 225, 274, 155, 172, 174, 285, 263]))
NODE_FEATURE_NAMES = (
    [f'aa_{aa}' for aa in AA] + ['aa_unknown'] +
    ['hydropathy_over_4_5', 'sidechain_charge', 'polar', 'aromatic',
     'glycine', 'proline', 'relative_sasa', 'log1p_sasa_over_6',
     'ca_neighbors_6A_over_32', 'ca_neighbors_8A_over_32',
     'ca_neighbors_10A_over_32', 'knn8_mean_distance_over_10',
     'knn8_std_distance_over_10', 'knn8_min_distance_over_10',
     'knn8_max_distance_over_10', 'surface_owner_count_over_8',
     'has_sampled_surface_point']
)
EDGE_FEATURE_NAMES = (
    ['distance_over_10', 'sequential_bond', 'same_chain',
     'log1p_sequence_separation_over_log1000'] +
    [f'rbf_distance_center_{i}A' for i in range(17)]
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def antibody_pairing_diagnostic(text, pdb, antigen_chain, selected_chains,
                               contact_radius=5., min_contacts=10):
    """Audit copy selection and propose a jointly connected chain combination.

    The historical pilot independently picked the nearest chain in each antibody
    COMPND entity, which can pair heavy/light chains from different Fab copies.
    This utility enumerates joint choices and requires an antibody-chain contact
    graph to be connected. It is a structural heuristic, *not* SAbDab curation;
    crystallographic contacts can still connect biologically unrelated chains.
    Nothing returned by this utility modifies the preserved historical dataset.
    """
    structure = PDBParser(QUIET=True).get_structure(pdb, io.StringIO(text))[0]
    compounds = parse_pdb_header(io.StringIO(text))['compound']
    words = ['antibody', 'immunoglobulin', 'fab', 'igg', 'heavy chain',
             'light chain', 'fv fragment', 'nanobody']
    groups = []
    for compound in compounds.values():
        if any(word in compound.get('molecule', '').lower() for word in words):
            chains = [chain.strip().upper() for chain in compound.get('chain', '').split(',')]
            groups.append([chain for chain in chains if chain in structure and len(residues(structure[chain])) >= 10])
    groups = [group for group in groups if group]
    if np.prod([len(group) for group in groups]) > 10000:
        raise ValueError('Too many antibody-copy combinations for a pilot diagnostic')
    atoms = {chain: atoms_for(residues(structure[chain]))[0]
             for group in groups for chain in group}
    pair_cache = {}
    for first, second in itertools.combinations(atoms, 2):
        # Count atoms from each chain lying within contact_radius of the other.
        # This is bounded and avoids materializing a large all-pairs atom matrix.
        dist_first = cKDTree(atoms[second]).query(atoms[first])[0]
        dist_second = cKDTree(atoms[first]).query(atoms[second])[0]
        count = min(int((dist_first < contact_radius).sum()), int((dist_second < contact_radius).sum()))
        pair_cache[frozenset((first, second))] = dict(first=first, second=second,
                                                    min_distance_A=float(dist_first.min()),
                                                    contacting_atoms_each_side_min=count)

    def describe(chains):
        pairs = [pair_cache[frozenset(pair)] for pair in itertools.combinations(chains, 2)]
        visited = {chains[0]} if chains else set()
        while True:
            before = len(visited)
            for pair in pairs:
                if (pair['contacting_atoms_each_side_min'] >= min_contacts and
                        (pair['first'] in visited or pair['second'] in visited)):
                    visited.update((pair['first'], pair['second']))
            if len(visited) == before:
                break
        return dict(chains=list(chains), connected=len(visited) == len(chains), pairs=pairs)

    antigen_atoms, antigen_owners = atoms_for(residues(structure[antigen_chain]))
    candidates = []
    for combination in itertools.product(*groups):
        if len(set(combination)) != len(combination):
            continue
        description = describe(combination)
        if not description['connected']:
            continue
        antibody_atoms = np.concatenate([atoms[chain] for chain in combination])
        distance = cKDTree(antibody_atoms).query(antigen_atoms)[0]
        contact_residues = len(set(antigen_owners[distance < 4.].tolist()))
        description['antigen_contact_residues_4A'] = contact_residues
        candidates.append(description)
    best = max(candidates, key=lambda candidate: candidate['antigen_contact_residues_4A']) if candidates else None
    return dict(historical=describe(selected_chains), suggested_connected_copy=best,
                contact_radius_A=contact_radius, min_contacting_atoms_each_side=min_contacts,
                selection_status='diagnostic only; historical dataset is preserved',
                limitation='geometric connectivity is a heuristic and does not establish biological assembly')


def isolated_partner_sasa(residue_list, n_points=100):
    """Shrake-Rupley ASA with 1.4A probe and standard element-specific radii.

    Copies only this partner's canonical protein residues into a new structure;
    antibody or antigen binding partners and crystallographic waters are absent.
    """
    structure = Structure.Structure('isolated_partner')
    model = Model.Model(0)
    structure.add(model)
    copied = []
    for residue in residue_list:
        chain_id = residue.get_parent().id
        if chain_id not in model:
            model.add(Chain.Chain(chain_id))
        # Entity.copy() detaches the copied residue's parent. deepcopy(residue)
        # would recursively duplicate the entire enclosing crystallographic model.
        duplicate = residue.copy()
        model[chain_id].add(duplicate)
        copied.append(duplicate)
    ShrakeRupley(probe_radius=1.4, n_points=n_points).compute(structure, level='R')
    return np.asarray([residue.sasa for residue in copied], dtype=np.float32)


def residue_graph(pos, chain_index, sequence_index, radius=8.0):
    """Directed spatial contacts plus CA-adjacent sequential edges.

    Sequential bonds require one observed sequence step in the same chain and
    CA distance <=4.5A. This prevents bridging missing structural segments. Graph
    edge features are scalar rigid-motion invariants, with source->target order.
    """
    xyz = np.asarray(pos, dtype=np.float64)
    spatial = cKDTree(xyz).query_pairs(radius, output_type='ndarray')
    pairs = {tuple(map(int, pair)) for pair in spatial}
    sequential = set()
    for i in range(len(pos)-1):
        j = i+1
        if (chain_index[i] == chain_index[j] and
                sequence_index[j] == sequence_index[i]+1 and
                np.linalg.norm(xyz[i]-xyz[j]) <= 4.5):
            sequential.add((i, j))
            pairs.add((i, j))
    if not pairs:
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0, len(EDGE_FEATURE_NAMES)))
    directed = sorted((i, j) for pair in pairs for i, j in (pair, pair[::-1]))
    edge_index = torch.tensor(directed, dtype=torch.long).T.contiguous()
    source, target = edge_index.numpy()
    distance = np.linalg.norm(xyz[source]-xyz[target], axis=1)
    same_chain = np.asarray(chain_index)[source] == np.asarray(chain_index)[target]
    separation = np.abs(np.asarray(sequence_index)[source]-np.asarray(sequence_index)[target])
    separation = np.where(same_chain, np.log1p(separation)/np.log(1000), 1.)
    sequential_flag = [tuple(sorted((i, j))) in sequential for i, j in directed]
    rbf = np.exp(-.5*(distance[:, None]-np.arange(17)[None, :])**2)
    edge_attr = np.concatenate([np.stack([distance/10, sequential_flag,
                                          same_chain, separation], axis=1), rbf], axis=1)
    return edge_index, torch.tensor(edge_attr, dtype=torch.float32)


class FrozenESM2:
    """Official frozen ESM2-8M residue embeddings, cached by exact chain sequence.

    Each antibody chain is embedded separately, avoiding an artificial peptide
    between heavy and light chains. No fine-tuning or task labels are involved.
    """
    def __init__(self, cache_dir: Path):
        import esm
        self.model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        self.model.eval().requires_grad_(False)
        self.batch_converter = alphabet.get_batch_converter()
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, sequence: str):
        key = hashlib.sha256(sequence.encode('ascii')).hexdigest()
        path = self.cache_dir/f'{key}.pt'
        if path.exists():
            saved = torch.load(path, weights_only=True)
            if saved['sequence'] != sequence:
                raise ValueError('ESM sequence cache mismatch')
            return saved['embedding']
        if len(sequence) > 1022:
            raise ValueError('ESM2 context exceeded; no silent truncation is allowed')
        _, _, tokens = self.batch_converter([('partner_chain', sequence)])
        with torch.inference_mode():
            embedding = self.model(tokens, repr_layers=[6])['representations'][6][0, 1:len(sequence)+1].clone()
        torch.save(dict(sequence=sequence, embedding=embedding), path)
        return embedding


def build_partner(residue_list, surface, surface_raw_pos, embedder=None, sasa_points=100):
    """Build one partner's invariant features and surface-residue incidence graph."""
    sequence = ''.join(seq1(residue.resname) for residue in residue_list)
    if sequence != surface['sequence']:
        raise ValueError('raw residues and cached surface sequence disagree')
    chains = [residue.get_parent().id for residue in residue_list]
    chain_ids = list(dict.fromkeys(chains))
    chain_index = np.asarray([chain_ids.index(chain) for chain in chains])
    sequence_index = np.zeros(len(chains), dtype=np.int64)
    for chain in chain_ids:
        indices = np.flatnonzero(np.asarray(chains) == chain)
        sequence_index[indices] = np.arange(len(indices))
    ca = np.asarray([residue['CA'].coord for residue in residue_list], dtype=np.float64)
    # Align residue coordinates with the original surface's independently centered
    # frame; ag_res coordinates can never expose the antigen-antibody complex pose.
    surface_origin = np.asarray(surface_raw_pos[0])-surface['pos'][0].numpy()
    pos = torch.tensor(ca-surface_origin, dtype=torch.float32)
    neighbors = cKDTree(ca)
    local_dist = neighbors.query(ca, k=min(9, len(ca)))[0][:, 1:]
    density = [np.asarray([len(row)-1 for row in neighbors.query_ball_point(ca, radius)])/32
               for radius in (6., 8., 10.)]
    sasa = isolated_partner_sasa(residue_list, n_points=sasa_points)
    rsa = np.minimum(sasa/np.asarray([MAX_ASA[aa] for aa in sequence]), 1.5)
    owner = surface['residue'].long()
    counts = torch.bincount(owner, minlength=len(residue_list)).numpy()
    amino = np.eye(21, dtype=np.float32)[[AA.find(aa) if aa in AA else 20 for aa in sequence]]
    chemical = np.asarray([[HYDROPATHY[aa]/4.5, int(aa in 'KR')-int(aa in 'DE'),
                            aa in 'DENQHKRSTY', aa in 'FWHY', aa == 'G', aa == 'P']
                           for aa in sequence], dtype=np.float32)
    geometry = np.stack([rsa, np.log1p(sasa)/6, *density,
                         local_dist.mean(1)/10, local_dist.std(1)/10,
                         local_dist.min(1)/10, local_dist.max(1)/10,
                         counts/8, counts > 0], axis=1)
    x = torch.tensor(np.concatenate([amino, chemical, geometry], axis=1), dtype=torch.float32)
    assert x.shape[1] == len(NODE_FEATURE_NAMES)
    edge_index, edge_attr = residue_graph(pos, chain_index, sequence_index)
    # Every point maps to its generating heavy atom's residue, not nearest CA.
    surface_edge = torch.stack([torch.arange(len(owner)), owner])
    displacement = surface['pos']-pos[owner]
    surface_edge_attr = displacement.norm(dim=-1, keepdim=True)/10
    result = dict(x=x, pos=pos, edge_index=edge_index, edge_attr=edge_attr,
                  chain_index=torch.tensor(chain_index), sequence_index=torch.tensor(sequence_index),
                  sasa=torch.tensor(sasa), rsa=torch.tensor(rsa, dtype=torch.float32),
                  surface_edge_index=surface_edge, surface_edge_attr=surface_edge_attr,
                  surface_count=torch.tensor(counts), sequence=sequence,
                  residue_ids=[(residue.get_parent().id, residue.id[1], residue.id[2]) for residue in residue_list])
    if embedder is not None:
        esm = torch.empty(len(sequence), 320)
        for chain in chain_ids:
            indices = np.flatnonzero(np.asarray(chains) == chain)
            chain_sequence = ''.join(sequence[index] for index in indices)
            esm[indices] = embedder(chain_sequence)
        result['esm'] = esm
    return result


def prepare_residue_pilot(root: Path, with_esm=True, sasa_points=100):
    source = root/'data/processed/pilot.pt'
    original = torch.load(source, weights_only=False)
    cache = root/'data/processed/esm2_t6_8M_UR50D'
    embedder = FrozenESM2(cache) if with_esm else None
    enriched, records = [], []
    for sample in original:
        pdb = sample['id']
        raw = root/f'data/raw/{pdb}.pdb'
        raw_text = raw.read_text(encoding='utf8')
        chain, ab_chains, ag_res, ab_res, labels = parse_complex(raw_text, pdb)
        pairing = antibody_pairing_diagnostic(raw_text, pdb, chain, ab_chains)
        # Regenerate label-independent surface coordinates only to recover their
        # centering origins. Exact agreement guards stale/cross-version caches.
        rng = np.random.default_rng(int(pdb, 36))
        raw_ag = sample_surface(ag_res, len(sample['ag']['pos']), rng)
        raw_ab = sample_surface(ab_res, len(sample['ab']['pos']), rng)
        for cached, generated in [(sample['ag'], raw_ag), (sample['ab'], raw_ab)]:
            torch.testing.assert_close(cached['pos'], generated['pos'], rtol=0, atol=0)
            torch.testing.assert_close(cached['residue'], generated['residue'], rtol=0, atol=0)
        ag = build_partner(ag_res, sample['ag'], raw_ag['raw_pos'], embedder, sasa_points)
        ab = build_partner(ab_res, sample['ab'], raw_ab['raw_pos'], embedder, sasa_points)
        ag['y'] = torch.tensor(labels, dtype=torch.float32)
        ag['eval_ids'] = sample['ag']['eval_ids'].clone()
        ag['eval_y'] = ag['y'][ag['eval_ids']]
        torch.testing.assert_close(ag['eval_y'], sample['ag']['eval_y'], rtol=0, atol=0)
        enriched.append(dict(**sample, ag_res=ag, ab_res=ab))
        records.append(dict(id=pdb, antigen_chain=chain, antibody_chains=ab_chains,
                            antigen_residues=len(ag_res), antibody_residues=len(ab_res),
                            antigen_directed_edges=ag['edge_index'].shape[1],
                            antibody_directed_edges=ab['edge_index'].shape[1],
                            evaluation_residues=len(ag['eval_ids']),
                            positive_evaluation_residues=int(ag['eval_y'].sum()),
                            antibody_copy_pairing=pairing,
                            raw_pdb_sha256=sha256(raw)))
        print('residue_features', pdb, len(ag_res), len(ab_res), 'esm' if with_esm else 'no_esm', flush=True)
    output = root/'data/processed/residue_pilot.pt'
    torch.save(enriched, output)
    checkpoint = Path(torch.hub.get_dir())/'checkpoints/esm2_t6_8M_UR50D.pt'
    manifest = dict(
        purpose='Auxiliary residue-context features on the original approximate 48-complex pilot',
        known_data_quality_issue='Historical antibody chains were chosen independently and may belong to different Fab copies; records include a joint-connectivity audit, but original data is preserved. Use curated data for primary conclusions.',
        original_surface_dataset_sha256=sha256(source), output_sha256=sha256(output),
        builder_sha256=sha256(Path(__file__)), node_feature_names=NODE_FEATURE_NAMES,
        edge_feature_names=EDGE_FEATURE_NAMES,
        graph=dict(spatial_radius_A=8., max_sequential_CA_distance_A=4.5,
                   coordinates='independently centered within each partner'),
        sasa=dict(algorithm='Biopython ShrakeRupley', probe_radius_A=1.4,
                  sphere_points=sasa_points, partner='isolated protein partner',
                  rsa_reference='Tien et al. 2013 theoretical maximum ASA'),
        embeddings=dict(model='esm2_t6_8M_UR50D', layer=6, dimension=320, frozen=True,
                        separate_antibody_chains=True, included=with_esm,
                        source='https://github.com/facebookresearch/esm',
                        checkpoint_sha256=sha256(checkpoint) if with_esm else None),
        labels=dict(heavy_atom_contact_A=4., directly_on_residues=True,
                    evaluation='identical sampled exposed residue IDs and labels as original pilot'),
        included=records)
    manifest_path = root/'results/residue_data_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return enriched, manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-esm', action='store_true')
    parser.add_argument('--sasa-points', type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(2)
    prepare_residue_pilot(Path(__file__).resolve().parents[2], not args.no_esm, args.sasa_points)
