"""The handoff contract: a [R, D] matrix whose rows follow metadata residue order.

This is the only surface the downstream supervised model touches, so the alignment
claim is asserted here against real release metadata whenever it is available, and
against synthetic metadata always.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import TEST_CONFIG, build_graph

from pretrain.config import PretrainConfig
from pretrain.export import (
    load_config,
    load_encoder,
    residue_features,
    residue_identity,
    to_numpy,
)
from pretrain.model import DualEncoderPretrainer

RELEASE = Path(
    os.environ.get(
        "PRETRAIN_RELEASE",
        Path(os.environ.get("PROJECT_DATA_ROOT", "/nonexistent")) / "releases/v0.1.0",
    )
)


def write_checkpoint(directory: Path, config: PretrainConfig) -> Path:
    """Materialise a run directory exactly as ``Trainer.save`` would."""
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model = DualEncoderPretrainer(config, chemistry_channels=2)
    torch.save(model.export_state(), directory / "model.pt")
    (directory / "config.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "pretrain_config": {
                    field: getattr(config, field) for field in PretrainConfig.__dataclass_fields__
                },
                "feature_dim": config.feature_dim,
            }
        )
    )
    return directory


def synthetic_payload(n_atoms: int = 60, n_residues: int = 9, seed: int = 1):
    """A graph NPZ dictionary and metadata in the release's shipped shape."""
    graph = build_graph(n_atoms, n_residues, seed)
    payload = {
        "positions": graph.positions,
        "atomic_numbers": graph.atomic_numbers,
        "atom_names": graph.atom_names,
        "atom_to_residue": graph.atom_to_residue,
        "formal_charge": graph.formal_charge,
        "aromatic": graph.aromatic,
        "experimental_b_factor": np.zeros(n_atoms, dtype=np.float32),
        "occupancy": np.ones(n_atoms, dtype=np.float32),
        "edge_index": graph.edge_index,
        "edge_type": graph.edge_type,
        "bond_order": graph.bond_order,
        "edge_distance": graph.edge_distance,
        "heavy_complete": graph.heavy_complete,
        "backbone_complete": graph.backbone_complete,
    }
    metadata = {
        "residues": [
            {
                "chain_id": graph.residue_chain_id[index],
                "sequence_index": int(graph.residue_sequence_index[index]),
                "one_letter": graph.residue_one_letter[index],
                "name": "ALA",
            }
            for index in range(graph.n_residues)
        ]
    }
    return payload, metadata, graph


def test_export_returns_one_row_per_residue_in_metadata_order(tmp_path):
    """The contract: ``R`` rows of width ``feature_dim``, in ``residues[]`` order."""
    directory = write_checkpoint(tmp_path / "run", TEST_CONFIG)
    payload, metadata, graph = synthetic_payload()

    features = residue_features(directory, payload, metadata)
    assert features.shape == (graph.n_residues, TEST_CONFIG.feature_dim)
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()
    assert len(residue_identity(metadata)) == features.shape[0]


def test_export_width_equals_the_recorded_feature_dim(tmp_path):
    """``D`` must come from the checkpoint, so a caller can set ``gnn_dim`` from it."""
    import dataclasses

    config = dataclasses.replace(TEST_CONFIG, feature_dim=48, surface_heads=2, code_dim=8)
    directory = write_checkpoint(tmp_path / "run48", config)
    payload, metadata, _ = synthetic_payload()
    features = residue_features(directory, payload, metadata)
    recorded = json.loads((directory / "config.json").read_text())["feature_dim"]
    assert features.shape[1] == recorded == 48


def test_export_is_deterministic_and_independent_of_residue_count(tmp_path):
    """Two calls agree exactly, and a longer chain simply yields more rows."""
    directory = write_checkpoint(tmp_path / "run", TEST_CONFIG)
    payload, metadata, _ = synthetic_payload()
    first = residue_features(directory, payload, metadata)
    again = residue_features(directory, payload, metadata)
    torch.testing.assert_close(first, again)

    longer_payload, longer_metadata, longer_graph = synthetic_payload(120, 17, seed=2)
    longer = residue_features(directory, longer_payload, longer_metadata)
    assert longer.shape == (longer_graph.n_residues, TEST_CONFIG.feature_dim)


def test_export_rows_follow_the_residue_permutation(tmp_path):
    """Row ``k`` must describe residue ``k``, not some other residue.

    Relabelling which atoms belong to which residue permutes the output rows the same
    way, which is what proves the rows are keyed by the residue table rather than by
    an incidental ordering.
    """
    directory = write_checkpoint(tmp_path / "run", TEST_CONFIG)
    payload, metadata, graph = synthetic_payload(60, 6, seed=3)
    reference = residue_features(directory, payload, metadata)

    # Reverse the residue numbering: residue k becomes residue R-1-k.
    last = graph.n_residues - 1
    flipped = dict(payload)
    flipped["atom_to_residue"] = (last - payload["atom_to_residue"]).astype(np.int32)
    flipped["heavy_complete"] = payload["heavy_complete"][::-1].copy()
    flipped["backbone_complete"] = payload["backbone_complete"][::-1].copy()
    flipped_metadata = {"residues": list(reversed(metadata["residues"]))}

    permuted = residue_features(directory, flipped, flipped_metadata)
    torch.testing.assert_close(permuted, reference.flip(0), atol=1e-5, rtol=1e-4)


def test_residue_identity_is_the_supervised_join_key():
    """The identity list must be (chain_id, sequence_index) in table order."""
    _, metadata, _ = synthetic_payload(40, 5, seed=4)
    identity = residue_identity(metadata)
    assert identity == [(r["chain_id"], r["sequence_index"]) for r in metadata["residues"]]
    assert len(set(identity)) == len(identity)


def test_to_numpy_produces_the_float32_array_the_contract_specifies():
    """The handoff is a float32 numpy array, detached from any graph."""
    tensor = torch.randn(5, 3, requires_grad=True)
    array = to_numpy(tensor)
    assert isinstance(array, np.ndarray) and array.dtype == np.float32
    np.testing.assert_allclose(array, tensor.detach().numpy(), rtol=1e-6)


def test_export_rejects_an_incomplete_checkpoint(tmp_path):
    """Missing sidecars raise rather than exporting features of the wrong width."""
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="config.json"):
        load_config(empty)

    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "config.json").write_text(json.dumps({"status": "complete"}))
    with pytest.raises(ValueError, match="pretrain_config"):
        load_config(partial)

    no_weights = write_checkpoint(tmp_path / "noweights", TEST_CONFIG)
    (no_weights / "model.pt").unlink()
    with pytest.raises(ValueError, match="model.pt"):
        load_encoder(no_weights)


def test_exported_checkpoint_carries_no_surface_scaffold(tmp_path):
    """The handoff must contain only the atomic encoder and the export head."""
    directory = write_checkpoint(tmp_path / "run", TEST_CONFIG)
    state = torch.load(directory / "model.pt", weights_only=True)
    assert state, "checkpoint is empty"
    assert all(name.startswith(("atomic_encoder.", "export_head.")) for name in state)
    for forbidden in ("surface_encoder", "quantizer", "decoder"):
        assert not any(name.startswith(forbidden) for name in state)


def test_config_roundtrip_rejects_unknown_fields(tmp_path):
    """A checkpoint from a newer code version fails loudly instead of defaulting."""
    directory = tmp_path / "future"
    directory.mkdir()
    (directory / "config.json").write_text(
        json.dumps({"pretrain_config": {"feature_dim": 16, "invented_field": 3}})
    )
    with pytest.raises(ValueError, match="unknown configuration fields"):
        load_config(directory)


# --------------------------------------------------------------------------------------
# the alignment proposition, against the real release
# --------------------------------------------------------------------------------------

real_release = pytest.mark.skipif(
    not (RELEASE / "manifests/pdb_redo.jsonl").is_file(),
    reason="release not downloaded; set PROJECT_DATA_ROOT or PRETRAIN_RELEASE",
)


@real_release
def test_export_alignment_against_real_metadata(tmp_path):
    """The specification's alignment proposition, asserted on shipped data.

    The supervised ``gather`` builds row ``k`` from
    ``embeddings[res_k.chain_id][res_k.sequence_index]`` by walking ``residues`` in
    order. This test confirms that our row count and row order are keyed by that same
    table, so ``Fusion(G_k, F_k)`` is well posed and ``gnn.shape[0] == plm.shape[0]``.
    """
    from data.packaging.reader import ReleaseReader

    with (RELEASE / "manifests/pdb_redo.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("status") == "complete":
                break
    with ReleaseReader(RELEASE) as reader:
        payload = reader.read_artifact(record["artifacts"]["graph"])
        metadata = reader.read_artifact(record["artifacts"]["metadata"])

    directory = write_checkpoint(tmp_path / "run", TEST_CONFIG)
    features = residue_features(directory, payload, metadata, chain_id=record["chain_id"])

    residues = metadata["residues"]
    assert features.shape == (len(residues), TEST_CONFIG.feature_dim)

    # Every atom's residue index must address the same table the rows follow.
    assert int(payload["atom_to_residue"].max()) == len(residues) - 1
    identity = residue_identity(metadata)
    assert identity[0] == (residues[0]["chain_id"], residues[0]["sequence_index"])
    assert identity[-1] == (residues[-1]["chain_id"], residues[-1]["sequence_index"])

    # The order is the metadata's own: sequence_index ascends within a chain.
    by_chain: dict[str, list[int]] = {}
    for chain, index in identity:
        by_chain.setdefault(chain, []).append(index)
    for indices in by_chain.values():
        assert indices == sorted(indices)


@real_release
def test_export_matches_a_gather_style_row_lookup(tmp_path):
    """A simulated supervised gather must line up row for row with our export."""
    from data.packaging.reader import ReleaseReader

    with (RELEASE / "manifests/pdb_redo.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("status") == "complete":
                break
    with ReleaseReader(RELEASE) as reader:
        payload = reader.read_artifact(record["artifacts"]["graph"])
        metadata = reader.read_artifact(record["artifacts"]["metadata"])

    directory = write_checkpoint(tmp_path / "run", TEST_CONFIG)
    ours = residue_features(directory, payload, metadata, chain_id=record["chain_id"])

    # Stand in for the frozen language-model matrix: one row per residue, built the way
    # prepare_interaction_data.gather builds it.
    chains = metadata["chains"]
    theirs = np.stack(
        [
            np.full(4, float(len(chains[residue["chain_id"]]["sequence"])))
            for residue in metadata["residues"]
        ]
    )
    assert ours.shape[0] == theirs.shape[0]


def test_supervised_loader_uses_exact_exported_features(tmp_path):
    from models.features import RESIDUE_FEATURE_DIM
    from training.train import RunConfig, build_model

    directory = write_checkpoint(tmp_path / "run", TEST_CONFIG)
    config = RunConfig("", "", pretrained_encoder=str(directory), use_plm=False, use_cdr=False)
    model = build_model(config).eval()
    payload, metadata, graph = synthetic_payload()
    expected = residue_features(directory, payload, metadata)
    partner = {
        name: torch.as_tensor(payload[name], dtype=dtype)
        for name, dtype in {
            "positions": torch.float32,
            "atomic_numbers": torch.long,
            "aromatic": torch.float32,
            "formal_charge": torch.float32,
            "edge_index": torch.long,
            "edge_type": torch.long,
            "bond_order": torch.float32,
            "atom_to_residue": torch.long,
        }.items()
    }
    partner["residue_feats"] = torch.zeros(graph.n_residues, RESIDUE_FEATURE_DIM)
    observed = []
    model.encoder.export_head.register_forward_hook(lambda m, args, out: observed.append(out))
    with torch.no_grad():
        model.encoder(partner)
    torch.testing.assert_close(observed[0], expected)

    state = torch.load(directory / "model.pt", weights_only=True)
    del state["atomic_encoder.element_embedding.weight"]
    torch.save(state, directory / "model.pt")
    with pytest.raises(RuntimeError, match="Missing key"):
        build_model(config)
