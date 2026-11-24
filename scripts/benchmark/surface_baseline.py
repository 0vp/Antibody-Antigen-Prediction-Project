"""Adapt the authors' Surface-VQMAE attention block to the common residue benchmark."""

import argparse
import ast
import hashlib
import json
import math
import os
import tempfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F

from evaluation.metrics import ScoreCollector
from pretrain.config import SurfaceConfig
from pretrain.surface.generate import generate_surface
from pretrain.surface.patches import farthest_point_sample, morton_code
from training.dataset import DataConfig, ReleaseDataset
from training.train import RunConfig, learning_rate_at, set_seed

AUTHOR_SHA256 = "a0f3ba4c91e029b96e36c45e5fc93d0b344fabbbf8291ed16a275727da3ccb42"


def author_encoder(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != AUTHOR_SHA256:
        raise ValueError("upstream encoder source differs from the pinned revision")
    names = {"PositionWiseFeedForward", "MultiHeadAttention", "Encoder"}
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name in names]
    namespace = {"torch": torch, "nn": nn, "math": math}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["Encoder"]


def partner_features(part):
    # Generate each partner in isolation. Four samples per atom limit preprocessing cost.
    surf = generate_surface(
        part["positions"], part["atomic_numbers"], SurfaceConfig(points_per_atom=4), 230224
    )
    xyz = surf.points
    idx = farthest_point_sample(xyz.astype(np.float64), min(len(xyz), 96))
    centers = xyz[idx]
    centers = centers[np.argsort(morton_code(centers), kind="stable")]
    gap, neighborhood = cKDTree(xyz).query(centers, k=min(24, len(xyz)))
    neighborhood = neighborhood.reshape(len(centers), -1)
    gap = gap.reshape(neighborhood.shape)
    atoms = surf.point_to_atom[neighborhood]
    owner = part["atom_to_residue"][atoms]
    chemistry = part["atom_feats"][atoms, :9]
    point = np.concatenate(
        [chemistry, surf.curvature[neighborhood, None], gap[:, :, None] / 8], axis=-1
    )
    # Interpolate only within the antigen or within the antibody coordinate frame.
    mapping = part["atom_to_residue"]
    positions = np.zeros((len(part["plm_feats"]), 3))
    np.add.at(positions, mapping, part["positions"])
    positions /= np.bincount(mapping, minlength=len(positions)).clip(1)[:, None]
    dist, near = cKDTree(centers).query(positions, k=min(3, len(centers)))
    near = near.reshape(len(positions), -1)
    weight = np.maximum(dist.reshape(near.shape), 1e-6) ** -2
    weight /= weight.sum(axis=1, keepdims=True)
    return dict(
        centers=torch.from_numpy(centers),
        owner=torch.from_numpy(owner),
        near=torch.from_numpy(near),
        weight=torch.tensor(weight, dtype=torch.float32),
        point=torch.tensor(point, dtype=torch.float32),
        plm=torch.from_numpy(part["plm_feats"]),
    )


def cached_partner(part, graph_sha, cache):
    """Cache geometry independently of embeddings, with atomic writes across jobs."""
    path = cache / f"{graph_sha}.pt"
    if path.exists():
        result = torch.load(path, map_location="cpu", weights_only=True)
    else:
        result = partner_features(part)
        result.pop("plm")
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            torch.save(result, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return {**result, "plm": torch.from_numpy(part["plm_feats"])}


def prepared_examples(dataset, cache):
    """Read each archive serially and construct independent surfaces on worker threads."""
    cache.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))))

    def prepare(pair):
        record, item = pair
        return item, [
            cached_partner(item[p], record["artifacts"][p]["sha256"], cache)
            for p in ("antibody", "antigen")
        ]

    with ThreadPoolExecutor(workers) as pool:
        for first in range(0, len(dataset), workers):
            batch = [
                (dataset.records[i], dataset[i])
                for i in range(first, min(first + workers, len(dataset)))
            ]
            yield from pool.map(prepare, batch)


class SurfaceHead(nn.Module):
    def __init__(self, encoder, width=64, heads=4, layers=1):
        super().__init__()
        self.sequence = nn.Sequential(nn.LayerNorm(1280), nn.Linear(1280, width))
        self.points = nn.Sequential(
            nn.Linear(width + 11, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.ModuleList(
            encoder(width, width, heads, 0.1, partner="surface") for _ in range(layers)
        )
        self.coarse = nn.Linear(width, 1)
        self.fine = nn.Sequential(nn.Linear(width * 2, width), nn.SiLU(), nn.Linear(width, 1))

    def tokens(self, part):
        seq = self.sequence(part["plm"])
        point = torch.cat([part["point"], seq[part["owner"]]], dim=-1)
        return self.points(point).amax(1)[None], seq

    def forward(self, ab, ag):
        binder, _ = self.tokens(ab)
        antigen, seq = self.tokens(ag)
        centers = ag["centers"][None]
        distance = torch.cdist(centers, centers)
        patches = antigen
        for block in self.blocks:
            patches = block(patches, binder, distance)
        patches = patches[0]
        context = (patches[ag["near"]] * ag["weight"][:, :, None]).sum(1)
        return self.fine(torch.cat([seq, context], -1)).flatten(), self.coarse(patches).flatten()


def evaluate(model, items, threshold=None):
    model.eval()
    scores = ScoreCollector()
    with torch.no_grad():
        for ab, ag, y, mask in items:
            pred, _ = model(ab, ag)
            scores.add(pred[mask].sigmoid().cpu().numpy(), y[mask].cpu().numpy())
    return scores.summary("epitope", threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cohort", "source", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--author-weights", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = RunConfig(str(args.root), str(args.out), epochs=5, warmup_steps=10, seed=230224)
    set_seed(cfg.seed)
    device = torch.device("cuda")
    data = {}
    for split in ("train", "validation", "test"):
        dataset = ReleaseDataset(DataConfig(args.root, split, cohort=str(args.cohort)))
        samples = []
        for item, cpu_partners in prepared_examples(
            dataset, args.source.parent / "surface-features-v1"
        ):
            partners = [{k: v.to(device) for k, v in part.items()} for part in cpu_partners]
            samples.append(
                (
                    *partners,
                    torch.as_tensor(item["epitope_labels"], device=device, dtype=torch.float32),
                    torch.as_tensor(item["epitope_mask"], device=device),
                )
            )
        data[split] = samples
        print(split, len(samples), flush=True)
    encoder = author_encoder(args.source)
    if args.author_weights:
        path = args.author_weights
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != "1f4348daa6e2ddafdf3fb39d20dfb382f1132be90c916eb26b7bbbbab52c5afb"
        ):
            raise ValueError("upstream pretraining weights differ from pinned release")
        with torch.serialization.safe_globals([(OrderedDict, "easydict.EasyDict")]):
            state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        model = SurfaceHead(encoder, width=16, heads=8, layers=3)
        model.blocks.load_state_dict(
            {k.removeprefix("blocks."): v for k, v in state.items() if k.startswith("blocks.")},
            strict=True,
        )
    else:
        model = SurfaceHead(encoder)
    model = model.to(device)
    optim = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    rng = np.random.default_rng(cfg.seed)
    best = -1
    steps = 0
    total = cfg.epochs * math.ceil(len(data["train"]) / 2)
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(len(data["train"]))
        for start in range(0, len(order), 2):
            optim.zero_grad()
            group = order[start : start + 2]
            for index in group:
                ab, ag, y, mask = data["train"][index]
                logits, patch_logits = model(ab, ag)
                targets = y[mask]
                pos = (len(targets) - targets.sum()) / targets.sum().clamp_min(1)
                fine = F.binary_cross_entropy_with_logits(
                    logits[mask], targets, pos_weight=pos.clamp(1, 100)
                )
                # Fraction of scored patch-member points owned by positive residues.
                owners = ag["owner"]
                valid = mask[owners]
                counts = valid.sum(1)
                local = (y[owners] * valid).sum(1) / counts.clamp_min(1)
                coarse = F.binary_cross_entropy_with_logits(
                    patch_logits[counts > 0], local[counts > 0]
                )
                ((fine + coarse) / len(group)).backward()
            optim.param_groups[0]["lr"] = learning_rate_at(steps, total, cfg)
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optim.step()
            steps += 1
        metrics = evaluate(model, data["validation"])
        print(epoch, metrics, flush=True)
        if metrics["epitope_auprc"] > best:
            best = metrics["epitope_auprc"]
            torch.save(
                dict(model=model.state_dict(), validation=metrics, epoch=epoch),
                args.out / "best.pt",
            )
    state = torch.load(args.out / "best.pt", weights_only=True)
    model.load_state_dict(state["model"])
    metrics = evaluate(model, data["test"], state["validation"]["epitope_threshold"])
    (args.out / "test.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("test", metrics)


if __name__ == "__main__":
    main()
