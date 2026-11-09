"""Shared builders for synthetic chains.

Tests that need a whole sample go through ``build_sample`` so every suite exercises the
same construction path the real loader uses: a validated graph, a generated surface,
chemistry, patches, the atom correspondence and point neighbourhoods.
"""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pretrain.config import PretrainConfig, SurfaceConfig
from pretrain.data.collate import collate
from pretrain.data.graph import AtomicGraph
from pretrain.data.reader import ChainSample, surface_neighbors
from pretrain.surface.chemistry import point_chemistry
from pretrain.surface.correspond import atom_neighborhoods
from pretrain.surface.generate import generate_surface
from pretrain.surface.patches import build_patches

#: A small surface configuration: enough candidates to cover a toy chain, few enough
#: that a test suite stays fast.
TEST_SURFACE = SurfaceConfig(points_per_atom=8)

#: A small model configuration. The widths stay divisible by the head count.
TEST_CONFIG = PretrainConfig(
    feature_dim=32,
    atom_layers=2,
    atom_hidden=32,
    rbf_bins=8,
    point_layers=1,
    point_neighbors=8,
    surface_layers=1,
    surface_heads=2,
    patch_size=8,
    downsample_ratio=0.2,
    codebook_size=16,
    code_dim=8,
    decoder_layers=1,
    max_steps=100,
    warmup_steps=1,
    graphs_per_batch=2,
)


def build_graph(n_atoms: int, n_residues: int, seed: int, scale: float = 4.0) -> AtomicGraph:
    """A synthetic chain with a plausible covalent backbone and spatial neighbours.

    Residues are contiguous runs of atoms, as in the real release, so every residue
    owns at least one atom and residue pooling is well defined.
    """
    rng = np.random.default_rng(seed)
    positions = rng.normal(scale=scale, size=(n_atoms, 3)).astype(np.float32)
    numbers = rng.choice([6, 7, 8, 16], size=n_atoms).astype(np.int16)

    # Contiguous residue runs, every residue non-empty.
    boundaries = np.sort(rng.choice(np.arange(1, n_atoms), size=n_residues - 1, replace=False))
    atom_to_residue = np.zeros(n_atoms, dtype=np.int32)
    atom_to_residue[boundaries] = 1
    atom_to_residue = np.cumsum(atom_to_residue).astype(np.int32)

    # A covalent chain through consecutive atoms, plus spatial neighbours within 5 A.
    chain = np.stack([np.arange(n_atoms - 1), np.arange(1, n_atoms)], axis=1)
    spatial = cKDTree(positions).query_pairs(5.0, output_type="ndarray")
    covalent_codes = {(int(a), int(b)) for a, b in chain}
    spatial = np.array(
        [pair for pair in spatial if (int(pair[0]), int(pair[1])) not in covalent_codes],
        dtype=np.int64,
    ).reshape(-1, 2)

    pairs = np.concatenate([chain, spatial], axis=0)
    kinds = np.concatenate(
        [np.zeros(len(chain), dtype=np.int8), np.ones(len(spatial), dtype=np.int8)]
    )
    edge_index = np.concatenate([pairs, pairs[:, ::-1]]).T.astype(np.int32)
    edge_type = np.concatenate([kinds, kinds]).astype(np.int8)
    bond_order = (edge_type == 0).astype(np.float32)

    graph = AtomicGraph(
        chain_id=f"toy{seed}:A",
        positions=positions,
        atomic_numbers=numbers,
        atom_names=np.array(["C"] * n_atoms),
        atom_to_residue=atom_to_residue,
        formal_charge=np.zeros(n_atoms, dtype=np.int8),
        aromatic=np.zeros(n_atoms, dtype=bool),
        edge_index=edge_index,
        edge_type=edge_type,
        bond_order=bond_order,
        edge_distance=np.linalg.norm(
            positions[edge_index[0]] - positions[edge_index[1]], axis=1
        ).astype(np.float32),
        residue_one_letter=tuple("A" * (int(atom_to_residue.max()) + 1)),
        residue_chain_id=tuple("A" * (int(atom_to_residue.max()) + 1)),
        residue_sequence_index=np.arange(int(atom_to_residue.max()) + 1, dtype=np.int32),
        heavy_complete=np.ones(int(atom_to_residue.max()) + 1, dtype=bool),
        backbone_complete=np.ones(int(atom_to_residue.max()) + 1, dtype=bool),
    )
    graph.validate()
    return graph


def build_sample(
    n_atoms: int = 90,
    n_residues: int = 14,
    seed: int = 1,
    config: PretrainConfig = TEST_CONFIG,
    surface: SurfaceConfig = TEST_SURFACE,
    graph: AtomicGraph | None = None,
) -> ChainSample:
    """Build one complete, validated synthetic sample."""
    graph = graph if graph is not None else build_graph(n_atoms, n_residues, seed)
    generated = generate_surface(graph.positions, graph.atomic_numbers, surface, seed=seed)
    patches = build_patches(generated.points, config)
    sample = ChainSample(
        chain_id=graph.chain_id,
        graph=graph,
        surface=generated,
        chemistry=point_chemistry(graph, generated, surface),
        patches=patches,
        correspondence=atom_neighborhoods(patches.centers, graph.positions, config),
        point_neighbors=surface_neighbors(generated, config),
    )
    sample.validate()
    return sample


def build_batch(count: int = 2, config: PretrainConfig = TEST_CONFIG):
    """Collate ``count`` distinct synthetic chains into one batch."""
    return collate([build_sample(seed=index + 1, config=config) for index in range(count)])


@pytest.fixture
def sample() -> ChainSample:
    """One synthetic sample."""
    return build_sample()


@pytest.fixture
def batch():
    """A two-chain synthetic batch."""
    return build_batch()
