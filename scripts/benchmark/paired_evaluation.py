"""Paired test-set AP by complex with uncertainty from resampling antigen groups."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from surface_baseline import SurfaceHead, author_encoder, prepared_examples

from evaluation.metrics import average_precision
from training.dataset import DataConfig, ReleaseDataset, collate, move_to_device
from training.train import RunConfig, build_model


def load_surface(path, source, pretrained):
    config = dict(width=16, heads=8, layers=3) if pretrained else {}
    model = SurfaceHead(author_encoder(source), **config)
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    # The first one-block pilot used the singular module name.
    state = {("blocks.0." + k[8:] if k.startswith("encoder.") else k): v for k, v in state.items()}
    model.load_state_dict(state)
    return model.cuda().eval()


def load_atomic(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = RunConfig(**state["config"])
    config.pretrained_encoder = None
    config.random_atomic_config = None
    model = build_model(config)
    model.load_state_dict(state["model"])
    return model.cuda().eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "resources", "first_run", "pretrained_run", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--no-code-run", type=Path)
    args = parser.parse_args()
    source = args.resources / "surfformer_v1.py"
    reference = "surface-pretrained"
    paths = {
        name: args.first_run / name
        for name in ("surface", "atomic-10k", "atomic-100k", "atomic-random", "esm-only")
    }
    paths[reference] = args.pretrained_run / reference
    if args.no_code_run:
        paths["atomic-no-code-100k"] = args.no_code_run
    models = {
        name: (
            load_surface(p / "best.pt", source, name == reference)
            if name.startswith("surface")
            else load_atomic(p / "best.pt")
        )
        for name, p in paths.items()
    }
    dataset = ReleaseDataset(
        DataConfig(args.root, "test", cohort=str(args.resources / "cohort.json"))
    )
    rows = []
    prepared = prepared_examples(dataset, args.resources / "surface-features-v1")
    for record, (item, cpu_partners) in zip(dataset.records, prepared, strict=True):
        batch = move_to_device(collate([item]), torch.device("cuda"))
        partners = [{k: v.cuda() for k, v in part.items()} for part in cpu_partners]
        y = item["epitope_labels"]
        mask = item["epitope_mask"]
        scores = {}
        for name, model in models.items():
            if name.startswith("surface"):
                logits, _ = model(*partners)
            else:
                logits = model(batch)["epitope_logits"][0]
            scores[name] = average_precision(logits.sigmoid().cpu().numpy()[mask], y[mask])
        rows.append({"id": item["example_id"], "group": record["group_id"], "ap": scores})
    names = list(paths)
    values = np.array([[r["ap"][n] for n in names] for r in rows])
    defined = np.isfinite(values).all(1)
    groups = np.array([r["group"] for r in rows])[defined]
    values = values[defined]
    for i, name in enumerate(names):
        reported = json.loads((paths[name] / "test.json").read_text())["epitope_auprc_per_example"]
        if not np.isclose(values[:, i].mean(), reported, atol=0.0001):
            raise ValueError(f"{name} macro AP mismatch: {values[:, i].mean()} vs {reported}")
    unique = np.unique(groups)
    rng = np.random.default_rng(230224)
    sums = np.stack([values[groups == g].sum(0) for g in unique])
    counts = np.array([(groups == g).sum() for g in unique])
    draws = rng.integers(len(unique), size=(5000, len(unique)))
    sampled = sums[draws].sum(1) / counts[draws].sum(1)[:, None]

    def paired(name, ref):
        i, j = names.index(name), names.index(ref)
        lo, hi = np.quantile(sampled[:, i] - sampled[:, j], [0.025, 0.975])
        return dict(
            delta=float((values[:, i] - values[:, j]).mean()), low=float(lo), high=float(hi)
        )

    result = {
        "complexes": len(values),
        "groups": len(unique),
        "resamples": len(draws),
        "versus_pretrained_surface": {n: paired(n, reference) for n in names if n != reference},
        "versus_random_atomic": {
            n: paired(n, "atomic-random") for n in ("atomic-10k", "atomic-100k")
        },
        "per_complex": rows,
    }
    if args.no_code_run:
        result["no_code_ablation"] = {
            name: paired("atomic-no-code-100k", name)
            for name in ("atomic-100k", "atomic-random", reference)
        }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("paired evaluation complete", len(values), len(unique))


if __name__ == "__main__":
    main()
