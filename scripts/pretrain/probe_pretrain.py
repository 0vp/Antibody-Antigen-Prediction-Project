"""A synthetic analytic probe: does pretraining really teach the atomic encoder
to predict a surface it has never seen?

Unit tests check each piece in isolation. This probe checks the claim the whole stage
rests on, on synthetic data, and it checks it the only way that is not circular:

* molecules are split into a training set and a **held-out** set;
* the model is scored on the held-out set by how well it rebuilds the three
  **externally defined** surface targets - patch point geometry, curvature and
  chemistry - which are properties of the data, not of the model;
* the same score is taken before and after a short pretraining run.

Code cross-entropy is deliberately excluded from the score. Its targets are the model's
own codebook indices, so it is not comparable between an untrained and a trained model.

Because every prediction for a hidden patch is produced from that patch's atomic
region, a fall in held-out reconstruction error means the atomic encoder - the only
component pretraining keeps - learned to predict surface structure from atoms alone.

Molecules come in two shapes, a compact ball and an extended strand, purely to give a
range of local geometries. Classifying those two apart would prove nothing: their graph
connectivity already differs, so even an untrained encoder separates them perfectly.

    uv run python scripts/pretrain/probe_pretrain.py --steps 600

Also reported, as a diagnostic rather than a gate, is the held-out R^2 of a linear
readout of per-residue features against per-residue surface curvature. It is not
expected to rise at this scale: an untrained network is already a strong random-feature
basis, and representation learning commonly reorganises information rather than making
it more linearly decodable.

The probe exits non-zero if the training loss fails to fall or if held-out
reconstruction of the external targets fails to improve.
"""

import argparse
import dataclasses
import json

import numpy as np
import torch
from scipy.spatial import cKDTree

from pretrain.config import PretrainConfig, SurfaceConfig
from pretrain.data.collate import collate
from pretrain.data.graph import AtomicGraph
from pretrain.data.reader import ChainSample, surface_neighbors
from pretrain.model import DualEncoderPretrainer
from pretrain.surface.chemistry import point_chemistry
from pretrain.surface.correspond import atom_neighborhoods
from pretrain.surface.generate import generate_surface
from pretrain.surface.patches import build_patches

#: Elements drawn for every molecule, so composition carries no shape signal.
PROBE_ELEMENTS = (6, 7, 8, 16)

#: Atoms per synthetic molecule, and residues they are grouped into.
PROBE_ATOMS = 60
PROBE_RESIDUES = 10

#: Spacing along the extended form, and radius of the compact form, in Angstrom.
EXTENDED_SPACING = 3.2
COMPACT_RADIUS = 4.0

#: Reconstruction terms whose targets come from the data rather than from the model.
EXTERNAL_TERMS = (
    "reconstruct_geometry",
    "reconstruct_curvature",
    "reconstruct_chemistry",
)

#: Molecules scored per held-out forward pass.
EVALUATION_BATCH = 2


def build_positions(compact: bool, rng: np.random.Generator) -> np.ndarray:
    """Lay out one molecule's atoms in the compact or the extended arrangement."""
    if compact:
        direction = rng.normal(size=(PROBE_ATOMS, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        radius = COMPACT_RADIUS * rng.uniform(size=(PROBE_ATOMS, 1)) ** (1 / 3)
        return (direction * radius).astype(np.float32)
    axis = np.arange(PROBE_ATOMS)[:, None] * EXTENDED_SPACING
    jitter = rng.normal(scale=0.3, size=(PROBE_ATOMS, 3))
    return (np.concatenate([axis, np.zeros((PROBE_ATOMS, 2))], axis=1) + jitter).astype(np.float32)


def build_molecule(compact: bool, seed: int) -> AtomicGraph:
    """One synthetic chain with a covalent backbone and spatial neighbours."""
    rng = np.random.default_rng(seed)
    positions = build_positions(compact, rng)
    numbers = rng.choice(PROBE_ELEMENTS, size=PROBE_ATOMS).astype(np.int16)
    atom_to_residue = np.repeat(np.arange(PROBE_RESIDUES), PROBE_ATOMS // PROBE_RESIDUES).astype(
        np.int32
    )

    backbone = np.stack([np.arange(PROBE_ATOMS - 1), np.arange(1, PROBE_ATOMS)], axis=1)
    covalent = {(int(a), int(b)) for a, b in backbone}
    spatial = np.array(
        [
            pair
            for pair in cKDTree(positions).query_pairs(5.0, output_type="ndarray")
            if (int(pair[0]), int(pair[1])) not in covalent
        ],
        dtype=np.int64,
    ).reshape(-1, 2)

    pairs = np.concatenate([backbone, spatial], axis=0)
    kinds = np.concatenate(
        [np.zeros(len(backbone), dtype=np.int8), np.ones(len(spatial), dtype=np.int8)]
    )
    edge_index = np.concatenate([pairs, pairs[:, ::-1]]).T.astype(np.int32)
    edge_type = np.concatenate([kinds, kinds]).astype(np.int8)

    graph = AtomicGraph(
        chain_id=f"{'compact' if compact else 'extended'}{seed}:A",
        positions=positions,
        atomic_numbers=numbers,
        atom_names=np.array(["C"] * PROBE_ATOMS),
        atom_to_residue=atom_to_residue,
        formal_charge=np.zeros(PROBE_ATOMS, dtype=np.int8),
        aromatic=np.zeros(PROBE_ATOMS, dtype=bool),
        edge_index=edge_index,
        edge_type=edge_type,
        bond_order=(edge_type == 0).astype(np.float32),
        edge_distance=np.linalg.norm(
            positions[edge_index[0]] - positions[edge_index[1]], axis=1
        ).astype(np.float32),
        residue_one_letter=tuple("A" * PROBE_RESIDUES),
        residue_chain_id=tuple("A" * PROBE_RESIDUES),
        residue_sequence_index=np.arange(PROBE_RESIDUES, dtype=np.int32),
        heavy_complete=np.ones(PROBE_RESIDUES, dtype=bool),
        backbone_complete=np.ones(PROBE_RESIDUES, dtype=bool),
    )
    graph.validate()
    return graph


def build_sample(
    compact: bool, seed: int, config: PretrainConfig, surface: SurfaceConfig
) -> ChainSample:
    """A complete synthetic sample, through the same path the real loader uses."""
    graph = build_molecule(compact, seed)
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


def residue_curvature(sample: ChainSample) -> tuple[np.ndarray, np.ndarray]:
    """Mean surface curvature attributed to each residue.

    Output: ``(target, mask)`` per residue. A residue whose atoms generated no surface
    point is masked out rather than scored as zero curvature.
    """
    atoms = sample.graph.n_atoms
    totals = np.zeros(atoms)
    counts = np.zeros(atoms)
    np.add.at(totals, sample.surface.point_to_atom, sample.surface.curvature)
    np.add.at(counts, sample.surface.point_to_atom, 1.0)
    covered = counts > 0
    per_atom = np.zeros(atoms)
    per_atom[covered] = totals[covered] / counts[covered]

    residues = sample.graph.n_residues
    sums = np.zeros(residues)
    seen = np.zeros(residues)
    np.add.at(sums, sample.graph.atom_to_residue[covered], per_atom[covered])
    np.add.at(seen, sample.graph.atom_to_residue[covered], 1.0)
    mask = seen > 0
    target = np.zeros(residues)
    target[mask] = sums[mask] / seen[mask]
    return target, mask


def residue_features(model: DualEncoderPretrainer, samples: list[ChainSample]) -> list[np.ndarray]:
    """The exported per-residue features of every molecule."""
    model.eval()
    out = []
    with torch.no_grad():
        for sample in samples:
            out.append(model.residue_features(collate([sample])).numpy())
    model.train()
    return out


def ridge_r2(
    features: list[np.ndarray],
    targets: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    penalty: float = 1.0,
) -> float:
    """Held-out R^2 of a ridge regression, split by molecule.

    Splitting by molecule keeps rows that share a surface from landing on both sides of
    the split. R^2 is measured against the held-out mean, so predicting the average
    scores zero.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(features))
    half = max(1, len(order) // 2)

    def stack(indices):
        rows = [features[index][targets[index][1]] for index in indices]
        values = [targets[index][0][targets[index][1]] for index in indices]
        return np.concatenate(rows), np.concatenate(values)

    x_train, y_train = stack(order[:half])
    x_test, y_test = stack(order[half:])
    center = x_train.mean(axis=0)
    scale = x_train.std(axis=0) + 1e-6
    x_train = (x_train - center) / scale
    x_test = (x_test - center) / scale

    design = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=1)
    gram = design.T @ design + penalty * np.eye(design.shape[1])
    weights = np.linalg.solve(gram, design.T @ y_train)
    predicted = np.concatenate([x_test, np.ones((len(x_test), 1))], axis=1) @ weights

    spread = float(((y_test - y_test.mean()) ** 2).sum())
    if spread <= 0.0:
        return 0.0
    return 1.0 - float(((y_test - predicted) ** 2).sum()) / spread


def held_out_reconstruction(
    model: DualEncoderPretrainer, samples: list[ChainSample], seed: int
) -> dict[str, float]:
    """Mean reconstruction of the externally defined targets on unseen molecules."""
    model.eval()
    totals: dict[str, float] = {}
    passes = 0
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for start in range(0, len(samples), EVALUATION_BATCH):
            group = samples[start : start + EVALUATION_BATCH]
            if len(group) < 2:
                continue
            values = model(collate(group), generator).detached()
            for name in EXTERNAL_TERMS:
                totals[name] = totals.get(name, 0.0) + values[name]
            passes += 1
    model.train()
    if not passes:
        raise ValueError("need at least two held-out molecules to score")
    scores = {name: value / passes for name, value in totals.items()}
    scores["external_total"] = sum(scores.values())
    return scores


def probe_config(args: argparse.Namespace) -> PretrainConfig:
    """A deliberately small configuration: this is a sanity experiment, not a run."""
    return dataclasses.replace(
        PretrainConfig(),
        feature_dim=32,
        atom_layers=2,
        atom_hidden=32,
        rbf_bins=8,
        point_layers=1,
        point_neighbors=8,
        surface_layers=1,
        surface_heads=2,
        patch_size=8,
        codebook_size=32,
        code_dim=8,
        decoder_layers=1,
        learning_rate=args.learning_rate,
        max_steps=max(args.steps, 2),
        warmup_steps=1,
        seed=args.seed,
    )


def main() -> None:
    """Build the molecules, score held out, pretrain briefly, score again."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--molecules", type=int, default=20, help="Molecules per shape")
    parser.add_argument("--steps", type=int, default=600, help="Pretraining steps")
    parser.add_argument("--learning-rate", type=float, default=3.0e-3)
    parser.add_argument("--held-out", type=int, default=12, help="Molecules never trained on")
    parser.add_argument("--seed", type=int, default=230224)
    args = parser.parse_args()
    if args.molecules < 4 or args.steps < 1:
        parser.error("need at least 4 molecules per shape and 1 step")
    if args.held_out < 2:
        parser.error("need at least 2 held-out molecules")

    config = probe_config(args)
    surface = SurfaceConfig(points_per_atom=8)

    torch.manual_seed(args.seed)
    molecules = [
        build_sample(compact, args.seed + index, config, surface)
        for index in range(args.molecules)
        for compact in (True, False)
    ]
    if args.held_out >= len(molecules) - 2:
        parser.error("held-out set leaves too few molecules to train on")
    training, held_out = molecules[: -args.held_out], molecules[-args.held_out :]
    print(f"{len(training)} training molecules, {len(held_out)} held out", flush=True)

    model = DualEncoderPretrainer(config, chemistry_channels=2)
    before = held_out_reconstruction(model, held_out, args.seed)
    curvature = [residue_curvature(sample) for sample in held_out]
    r2_before = ridge_r2(residue_features(model, held_out), curvature, args.seed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    generator = torch.Generator().manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    losses = []
    for step in range(args.steps):
        picks = rng.choice(len(training), size=2, replace=False)
        optimizer.zero_grad(set_to_none=True)
        record = model(collate([training[int(index)] for index in picks]), generator)
        record.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        losses.append(float(record.total.detach()))
        if (step + 1) % 100 == 0:
            print(f"  step {step + 1} loss {losses[-1]:.4f}", flush=True)

    after = held_out_reconstruction(model, held_out, args.seed)
    r2_after = ridge_r2(residue_features(model, held_out), curvature, args.seed)

    window = min(5, len(losses))
    summary = {
        "training_molecules": len(training),
        "held_out_molecules": len(held_out),
        "steps": args.steps,
        "loss_first": round(sum(losses[:window]) / window, 4),
        "loss_last": round(sum(losses[-window:]) / window, 4),
        "held_out": {
            name: {
                "before": round(before[name], 4),
                "after": round(after[name], 4),
                "change": round(after[name] - before[name], 4),
            }
            for name in sorted(before)
        },
        "diagnostic_residue_curvature_r2": {
            "before": round(r2_before, 4),
            "after": round(r2_after, 4),
        },
    }
    print(json.dumps(summary, indent=2), flush=True)

    if summary["loss_last"] >= summary["loss_first"]:
        raise SystemExit("probe failed: the training loss did not fall")
    if after["external_total"] >= before["external_total"]:
        raise SystemExit(
            "probe failed: held-out surface reconstruction did not improve "
            f"({before['external_total']:.4f} -> {after['external_total']:.4f})"
        )
    print(
        "probe passed: on molecules it never trained on, the atomic encoder predicts "
        f"surface geometry and chemistry better ({before['external_total']:.4f} -> "
        f"{after['external_total']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
