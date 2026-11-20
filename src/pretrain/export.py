"""The contract function: one chain's graph to its per-residue feature matrix.

``residue_features(ckpt_dir, graph, metadata)`` returns a ``float32`` array of shape
``[R, D]`` whose row ``k`` describes ``metadata["residues"][k]``. ``D`` equals the
``feature_dim`` recorded in the checkpoint's ``config.json``, which is the value the
downstream fusion layer must be given as ``gnn_dim``.

Alignment argument. The supervised side builds its per-residue matrix ``G`` by walking
``metadata["residues"]`` in order and taking
``embeddings[res_k.chain_id][res_k.sequence_index]``. This function builds ``F_k`` by
pooling the atoms with ``atom_to_residue == k``. Both index the same residue table in
the same order, so ``F_k`` and ``G_k`` describe the same residue and
``Fusion(G_k, F_k)`` is well posed with ``F.shape[0] == G.shape[0]``. The claim is
asserted against real metadata in ``tests/test_pretrain_export.py``; it is never merely
assumed.

Nothing here loads the surface encoder, the quantiser or the decoder: a checkpoint
written by ``train.py`` contains only the atomic encoder and the export head.
"""

import json
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from pretrain.config import PretrainConfig
from pretrain.data.collate import PretrainBatch, collate
from pretrain.data.graph import AtomicGraph
from pretrain.data.reader import ChainSample
from pretrain.model import DualEncoderPretrainer
from pretrain.surface.correspond import Correspondence
from pretrain.surface.generate import Surface
from pretrain.surface.patches import Patches

#: Files a run directory must contain for export to be reproducible.
CHECKPOINT_FILE = "model.pt"
CONFIG_FILE = "config.json"


def load_config(ckpt_dir: Path) -> PretrainConfig:
    """Read the configuration a checkpoint was trained under.

    Raises ``ValueError`` if the sidecar is missing or names a field this version of
    ``PretrainConfig`` does not define, rather than silently falling back to defaults
    and exporting features of the wrong width.
    """
    path = Path(ckpt_dir) / CONFIG_FILE
    if not path.is_file():
        raise ValueError(f"Checkpoint directory has no {CONFIG_FILE}: {ckpt_dir}")
    stored = json.loads(path.read_text()).get("pretrain_config")
    if stored is None:
        raise ValueError(f"{path} does not record 'pretrain_config'")
    known = set(PretrainConfig.__dataclass_fields__)
    unknown = sorted(set(stored) - known)
    if unknown:
        raise ValueError(f"{path} records unknown configuration fields: {unknown}")
    stored.setdefault("export_projection", "linear_norm")
    return PretrainConfig(**stored)


def _single_chain_batch(graph: AtomicGraph, config: PretrainConfig) -> PretrainBatch:
    """Wrap one graph in a batch carrying only what residue pooling needs.

    Export runs the atomic encoder alone, so the surface, patch and correspondence
    tables are filled with the minimal well-formed placeholders that satisfy
    ``PretrainBatch.validate``. No surface is generated, which is what makes export
    cheap enough to run inside a downstream training loop.
    """
    placeholder_point = graph.positions[:1]
    surface = Surface(
        points=placeholder_point,
        normals=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        curvature=np.zeros(1, dtype=np.float32),
        point_to_atom=np.zeros(1, dtype=np.int32),
    )
    patches = Patches(
        centers=placeholder_point,
        center_index=np.zeros(1, dtype=np.int32),
        member_index=np.zeros((1, config.patch_size), dtype=np.int32),
    )
    sample = ChainSample(
        chain_id=graph.chain_id,
        graph=graph,
        surface=surface,
        chemistry=np.zeros((1, 2), dtype=np.float32),
        patches=patches,
        correspondence=Correspondence(
            patch_index=np.zeros(1, dtype=np.int32),
            atom_index=np.zeros(1, dtype=np.int32),
            counts=np.ones(1, dtype=np.int32),
        ),
        point_neighbors=np.zeros((1, config.point_neighbors), dtype=np.int32),
    )
    return collate([sample])


def load_encoder(
    ckpt_dir: str | Path, device: torch.device | str = "cpu"
) -> tuple[DualEncoderPretrainer, PretrainConfig]:
    """Rebuild the atomic encoder and export head from a run directory.

    Output: an evaluation-mode model and its configuration. The scaffold modules are
    constructed so the module tree matches, but their weights are never loaded and
    never run.
    """
    ckpt_dir = Path(ckpt_dir)
    config = load_config(ckpt_dir)
    path = ckpt_dir / CHECKPOINT_FILE
    if not path.is_file():
        raise ValueError(f"Checkpoint directory has no {CHECKPOINT_FILE}: {ckpt_dir}")
    state = torch.load(path, map_location=device, weights_only=True)
    model = DualEncoderPretrainer(config, chemistry_channels=2).to(device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"Checkpoint carries unexpected tensors: {sorted(unexpected)[:5]}")
    exported = [name for name in missing if name.startswith(("atomic_encoder.", "export_head."))]
    if exported:
        raise ValueError(f"Checkpoint is missing exported weights: {sorted(exported)[:5]}")
    model.eval()
    return model, config


def residue_features(
    ckpt_dir: str | Path,
    graph_npz: dict,
    metadata: dict,
    chain_id: str = "export",
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Produce the per-residue feature matrix a downstream fusion layer consumes.

    Input: a run directory, one chain's graph NPZ dictionary and its metadata
    dictionary, both exactly as ``ReleaseReader.read_artifact`` returns them.
    Output: a ``float32`` tensor of shape ``[R, feature_dim]`` on ``device``, row ``k``
    describing ``metadata["residues"][k]``.

    Guarantees: ``R == len(metadata["residues"])``; rows follow that list's order; the
    width equals the checkpoint's recorded ``feature_dim``. Works for any chain set,
    antibody or antigen.
    """
    model, config = load_encoder(ckpt_dir, device)
    graph = AtomicGraph.from_release(chain_id, graph_npz, metadata)
    batch = _single_chain_batch(graph, config).to(device)
    with torch.no_grad():
        features = model.residue_features(batch)
    if features.shape != (graph.n_residues, config.feature_dim):
        raise ValueError(
            f"export produced {tuple(features.shape)}, expected "
            f"{(graph.n_residues, config.feature_dim)}"
        )
    if not torch.isfinite(features).all():
        raise ValueError("export produced non-finite features")
    return features.to(torch.float32)


def residue_identity(metadata: dict) -> list[tuple[str, int]]:
    """The ordered residue identities the exported rows correspond to.

    Output: ``[(chain_id, sequence_index)]`` in ``metadata["residues"]`` order, which is
    exactly the key the supervised side indexes its language-model rows by. Comparing
    this list is how a caller proves the two matrices are row-aligned.
    """
    return [(str(r["chain_id"]), int(r["sequence_index"])) for r in metadata["residues"]]


def to_numpy(features: torch.Tensor) -> NDArray[np.float32]:
    """Detach an exported matrix into the float32 array the handoff specifies."""
    return features.detach().cpu().numpy().astype(np.float32)
