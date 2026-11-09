"""The atomic encoder: the only component pretraining keeps.

A continuous-filter message-passing network over the released atomic graph. Layer
``l`` computes

    h_i^{l+1} = gamma_l( h_i^l , sum_{j in N(i)} psi_l( h_i^l , h_j^l , phi(e_ij) ) )

with the edge embedding ``phi(e_ij)`` built only from a radial basis of the interatomic
distance, the bond order and the edge type. Every one of those is invariant to a global
rotation and translation, and the distance is recomputed from coordinates rather than
read from the file, so invariance is a property of this module.

Two poolings are exposed, both plain means over a segment: per residue, which produces
the exported feature rows, and per patch atomic region, which produces the embeddings
the objectives align and decode.
"""

import torch
from torch import Tensor, nn

from pretrain.config import PretrainConfig
from pretrain.data.collate import PretrainBatch, segment_mean
from pretrain.encoders.geometry import GaussianBasis, pairwise_distances

#: Atomic numbers the release can contain, mapped to consecutive embedding rows.
SUPPORTED_ELEMENTS = (6, 7, 8, 16, 34)

#: Distinct ``edge_type`` values: covalent and spatial.
EDGE_TYPES = 2

#: Scalar atom properties appended to the element embedding: charge and aromaticity.
SCALAR_ATOM_FEATURES = 2


class AtomicMessageLayer(nn.Module):
    """One continuous-filter message-passing step.

    The message is ``psi(h_i, h_j, phi_ij)`` and the update is a residual MLP, so depth
    does not wash out the input embedding.
    """

    def __init__(self, width: int, edge_width: int, hidden: int):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(2 * width + edge_width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, width),
        )
        self.update = nn.Sequential(
            nn.Linear(2 * width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, width),
        )
        self.norm = nn.LayerNorm(width)

    def forward(self, features: Tensor, edge_index: Tensor, edge_features: Tensor) -> Tensor:
        """Input ``[N, D]`` features; output ``[N, D]`` updated features."""
        source, target = edge_index[0], edge_index[1]
        messages = self.message(
            torch.cat([features[source], features[target], edge_features], dim=1)
        )
        # The accumulator takes its dtype from the messages it sums, not from
        # ``features``: under autocast the linear layers emit reduced precision while
        # ``features`` stays float32, and ``index_add_`` rejects a dtype mismatch.
        gathered = messages.new_zeros((features.shape[0], messages.shape[1]))
        # Edges are stored in both directions, so summing into the source aggregates
        # each atom's full neighbourhood exactly once per direction.
        gathered.index_add_(0, source, messages)
        return self.norm(features + self.update(torch.cat([features, gathered], dim=1)))


class AtomicEncoder(nn.Module):
    """Batched atomic graph to per-atom features, invariant to global rigid motion.

    ``forward`` returns ``[A, feature_dim]``. The pooling helpers turn that into the
    per-residue rows the downstream head consumes and the per-region rows the
    pretraining objectives consume.
    """

    def __init__(self, config: PretrainConfig):
        super().__init__()
        self.config = config
        width = config.feature_dim
        self.register_buffer("element_lookup", self._build_element_lookup(), persistent=True)
        self.element_embedding = nn.Embedding(len(SUPPORTED_ELEMENTS), width)
        self.atom_input = nn.Linear(width + SCALAR_ATOM_FEATURES, width)
        self.distance_basis = GaussianBasis(config.rbf_bins, config.rbf_cutoff)
        self.edge_type_embedding = nn.Embedding(EDGE_TYPES, config.rbf_bins)
        # Edge features: distance basis, type embedding, and the scalar bond order.
        edge_width = 2 * config.rbf_bins + 1
        self.layers = nn.ModuleList(
            AtomicMessageLayer(width, edge_width, config.atom_hidden)
            for _ in range(config.atom_layers)
        )

    @staticmethod
    def _build_element_lookup() -> Tensor:
        """Dense atomic-number to embedding-row table, with -1 marking unsupported."""
        table = torch.full((max(SUPPORTED_ELEMENTS) + 1,), -1, dtype=torch.long)
        for row, number in enumerate(SUPPORTED_ELEMENTS):
            table[number] = row
        return table

    def embed_atoms(self, batch: PretrainBatch) -> Tensor:
        """Map each atom's chemistry to an initial ``[A, feature_dim]`` embedding.

        Raises ``ValueError`` for an element outside the release's supported set rather
        than folding it into an arbitrary embedding row.
        """
        numbers = batch.atomic_numbers
        if int(numbers.max()) >= self.element_lookup.numel() or int(numbers.min()) < 0:
            raise ValueError("atomic number outside the supported table")
        rows = self.element_lookup[numbers]
        if bool((rows < 0).any()):
            unknown = sorted(set(numbers[rows < 0].tolist()))
            raise ValueError(f"unsupported atomic numbers {unknown}")
        scalars = torch.stack([batch.formal_charge, batch.aromatic], dim=1)
        return self.atom_input(torch.cat([self.element_embedding(rows), scalars], dim=1))

    def embed_edges(self, batch: PretrainBatch) -> Tensor:
        """Build the invariant edge features for every directed edge."""
        distances = pairwise_distances(batch.positions, batch.edge_index)
        return torch.cat(
            [
                self.distance_basis(distances),
                self.edge_type_embedding(batch.edge_type),
                batch.bond_order.unsqueeze(1),
            ],
            dim=1,
        )

    def forward(self, batch: PretrainBatch) -> Tensor:
        """Encode every atom in the batch.

        Input: a validated ``PretrainBatch``. Output: ``[A, feature_dim]`` float32.
        Guarantee: the result is unchanged by any rigid motion applied to
        ``batch.positions``.
        """
        features = self.embed_atoms(batch)
        edge_features = self.embed_edges(batch)
        for layer in self.layers:
            features = layer(features, batch.edge_index, edge_features)
        if not torch.isfinite(features).all():
            raise ValueError("atomic encoder produced non-finite features")
        return features

    @staticmethod
    def pool_residues(atom_features: Tensor, batch: PretrainBatch) -> Tensor:
        """Mean-pool atoms into their residues.

        Output ``[R, D]``, row ``k`` averaging the atoms whose ``atom_to_residue`` is
        ``k``. Every residue owns at least one atom, which ``AtomicGraph.validate``
        proves, so no row is empty.
        """
        pooled, counts = segment_mean(atom_features, batch.atom_to_residue, batch.total_residues)
        if bool((counts == 0).any()):
            raise ValueError("a residue owns no atom; the graph should have been rejected")
        return pooled

    @staticmethod
    def pool_regions(atom_features: Tensor, batch: PretrainBatch) -> tuple[Tensor, Tensor]:
        """Mean-pool each patch's atomic region.

        Output: ``([M, D], [M])`` region embeddings and a boolean mask that is false for
        a patch with no atom in range. An empty region yields a zero row, and the mask
        is how the objectives exclude it instead of training on a fabricated value.
        """
        gathered = atom_features[batch.region_atom]
        pooled, counts = segment_mean(gathered, batch.region_patch, batch.total_patches)
        return pooled, counts > 0
