"""Training and evaluation entry point for the interaction head.

Example:

    uv run python -m training.train \
        --data-root "$RELEASE_ROOT" --run-dir "$PROJECT_DATA_ROOT/runs/head-v1" \
        --epochs 20 --batch-size 4 --device auto

Checkpoints, a metrics JSONL log and the resolved configuration are written to
``--run-dir``. The release tag the run consumed is recorded alongside them, so a
result can always be traced back to the exact immutable data it used.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from evaluation.metrics import ScoreCollector
from models.encoder import ResidueEncoder, SequenceEncoder
from models.heads import EpitopeModel, InteractionHead
from models.losses import LossConfig, joint_loss
from pretrain.config import PretrainConfig
from pretrain.export import load_config
from training.dataset import DataConfig, ReleaseDataset, collate, move_to_device

#: Surface chemistry channels the pretraining stage writes: hydrogen-bond potential and
#: hydropathy. Fixed by `pretrain.surface.chemistry`, not a tunable.
CHEMISTRY_CHANNELS = 2

#: The validation metric the best checkpoint is selected on.
VALIDATION_METRIC = "epitope_auprc"


@dataclass
class RunConfig:
    data_root: str
    run_dir: str
    epochs: int = 20
    batch_size: int = 4
    accumulate: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 200
    grad_clip: float = 1.0
    width: int = 128
    encoder_layers: int = 4
    head_layers: int = 3
    heads: int = 8
    contact_head_dim: int = 32
    dropout: float = 0.1
    epitope_weight: float = 1.0
    contact_weight: float = 1.0
    contact_pos_weight: float = 50.0
    label_policy: str = "observed"
    use_augmentation: bool = False
    use_plm: bool = True
    use_cdr: bool = True
    pdb_disjoint_validation: bool = False
    pretrained_encoder: str | None = None
    cohort: str | None = None
    esm_only: bool = False
    atomic_config: dict | None = None
    random_atomic_config: str | None = None
    freeze_encoder: bool = False
    atom_pooling: str = "mean"
    surface_cache: str | None = None
    rsa_threshold: float | None = None
    branches: str = "atomic"
    pretrained_surface: str | None = None
    seed: int = 0
    num_workers: int = 0
    limit_train: int | None = None
    limit_eval: int | None = None
    device: str = "auto"
    patience: int = 5


def resolve_device(choice: str) -> torch.device:
    if choice != "auto":
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_encoder(config: RunConfig) -> torch.nn.Module:
    if config.esm_only:
        if (
            not config.use_plm
            or config.random_atomic_config
            or config.pretrained_encoder
            or config.freeze_encoder
        ):
            raise ValueError(
                "ESM-only requires sequence features and no atomic checkpoint or freeze flag"
            )
        return SequenceEncoder(config.width)
    state = None
    atomic_export = False
    if config.random_atomic_config and config.pretrained_encoder:
        raise ValueError("select either random atomic initialization or a pretrained checkpoint")
    if config.pretrained_encoder:
        path = Path(config.pretrained_encoder)
        if path.is_dir():
            path = path / "model.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "encoder" in state:
            config.atomic_config = state.get("config", {}).get("atomic_config")
            state = state["encoder"]
        atomic_export = any(name.startswith("atomic_encoder.") for name in state)
        if atomic_export:
            config.atomic_config = asdict(load_config(path.parent))
    elif config.random_atomic_config:
        config.atomic_config = asdict(load_config(Path(config.random_atomic_config)))
    atomic_config = PretrainConfig(**config.atomic_config) if config.atomic_config else None

    branches = tuple(config.branches.split("+"))
    surface_config = None
    if "surface" in branches:
        # The surface branch is the pretraining stage's own encoder, so it needs the
        # geometry settings that run was configured with.
        source = config.pretrained_surface or config.random_atomic_config
        if source is None:
            raise ValueError("the surface branch needs a pretraining run to read settings from")
        root = Path(source)
        root = root if root.is_dir() else root.parent
        surface_config = PretrainConfig(**asdict(load_config(root)))

    encoder = ResidueEncoder(
        width=config.width,
        layers=config.encoder_layers,
        dropout=config.dropout,
        plm_dim=1280 if config.use_plm else None,
        use_cdr=config.use_cdr,
        atomic_config=atomic_config,
        pooling=config.atom_pooling,
        branches=branches,
        surface_config=surface_config,
        chemistry_channels=CHEMISTRY_CHANNELS,
    )
    if atomic_export:
        allowed = ("atomic_encoder.", "export_head.")
        if any(not name.startswith(allowed) for name in state):
            raise ValueError("expected an atomic encoder export")
        for prefix, module in zip(allowed, (encoder.atoms, encoder.export_head), strict=True):
            module.load_state_dict(
                {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}, strict=True
            )
    elif state is not None:
        encoder.load_state_dict(state, strict=True)
    if config.pretrained_surface and encoder.surface is not None:
        full = torch.load(Path(config.pretrained_surface), map_location="cpu", weights_only=False)
        loaded = encoder.surface.load_pretrained(full["model"] if "model" in full else full)
        print(f"loaded {loaded} pretrained surface tensors", file=sys.stderr, flush=True)
    if config.freeze_encoder:
        # Freeze whichever representation branches exist; the fusion MLP and the head
        # stay trainable, which is what a frozen-feature comparison means.
        if encoder.atoms is not None:
            encoder.atoms.requires_grad_(False)
            encoder.export_head.requires_grad_(False)
        if encoder.surface is not None:
            encoder.surface.encoder.requires_grad_(False)
    return encoder


def build_model(config: RunConfig) -> EpitopeModel:
    encoder = build_encoder(config)
    head = InteractionHead(
        width=config.width,
        heads=config.heads,
        layers=config.head_layers,
        dropout=config.dropout,
        contact_head_dim=config.contact_head_dim,
    )
    return EpitopeModel(encoder, head)


def build_loader(config: RunConfig, split: str, shuffle: bool) -> DataLoader:
    data_config = DataConfig(
        root=Path(config.data_root),
        cohort=config.cohort,
        split=split,
        label_policy=config.label_policy,
        use_augmentation=config.use_augmentation and split == "train",
        use_plm=config.use_plm,
        use_cdr=config.use_cdr,
        pdb_disjoint_validation=config.pdb_disjoint_validation,
        limit=config.limit_train if split == "train" else config.limit_eval,
        surface_cache=Path(config.surface_cache) if config.surface_cache else None,
        rsa_threshold=config.rsa_threshold,
    )
    dataset = ReleaseDataset(data_config)
    sampler = None
    if shuffle and config.use_augmentation and split == "train":
        weights = dataset.sampling_weights()
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights), num_samples=len(dataset), replacement=True
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=config.num_workers,
        collate_fn=partial(collate, label_policy=config.label_policy, use_plm=config.use_plm),
        persistent_workers=config.num_workers > 0,
        drop_last=False,
    )


def learning_rate_at(step: int, total: int, config: RunConfig) -> float:
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(config.warmup_steps, 1)
    progress = (step - config.warmup_steps) / max(total - config.warmup_steps, 1)
    return config.learning_rate * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def evaluate(
    model: EpitopeModel,
    loader: DataLoader,
    device: torch.device,
    threshold: float | None = None,
    contact_threshold: float | None = None,
) -> dict[str, float]:
    """Pooled epitope and contact metrics over the loader's split."""
    model.eval()
    epitope = ScoreCollector()
    contact = ScoreCollector()
    for batch in loader:
        batch = move_to_device(batch, device)
        outputs = model(batch)
        epitope_probability = torch.sigmoid(outputs["epitope_logits"]).float().cpu().numpy()
        contact_probability = torch.sigmoid(outputs["contact_logits"]).float().cpu().numpy()
        epitope_mask = batch["epitope_mask"].cpu().numpy()
        contact_mask = batch["contact_mask"].cpu().numpy()
        epitope_labels = batch["epitope_labels"].cpu().numpy()
        contact_labels = batch["contact_labels"].cpu().numpy()
        for row in range(batch["size"]):
            selected = epitope_mask[row]
            if selected.any():
                epitope.add(epitope_probability[row][selected], epitope_labels[row][selected])
            pairs = contact_mask[row]
            if pairs.any():
                contact.add(contact_probability[row][pairs], contact_labels[row][pairs])

    metrics = epitope.summary("epitope", threshold)
    metrics.update(contact.summary("contact", contact_threshold))
    return metrics


def train(config: RunConfig) -> dict[str, float]:
    set_seed(config.seed)
    device = resolve_device(config.device)
    run_dir = Path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    train_loader = build_loader(config, "train", shuffle=True)
    validation_loader = build_loader(config, "validation", shuffle=False)
    model = build_model(config).to(device)
    (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    log = (run_dir / "metrics.jsonl").open("a")

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_config = LossConfig(
        epitope_weight=config.epitope_weight,
        contact_weight=config.contact_weight,
        contact_pos_weight=config.contact_pos_weight,
    )
    total_parameters = sum(p.numel() for p in model.parameters())
    print(
        f"device={device} parameters={total_parameters:,} train={len(train_loader.dataset)}",
        file=sys.stderr,
    )

    total_steps = max(config.epochs * math.ceil(len(train_loader) / config.accumulate), 1)
    step = 0
    best = {VALIDATION_METRIC: -1.0}
    stale = 0

    for epoch in range(config.epochs):
        model.train()
        started = time.time()
        running = 0.0
        optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(train_loader):
            batch = move_to_device(batch, device)
            outputs = model(batch)
            losses = joint_loss(outputs, batch, loss_config)
            group_start = index - index % config.accumulate
            group_size = min(config.accumulate, len(train_loader) - group_start)
            (losses["loss"] / group_size).backward()
            running += float(losses["loss"].detach())
            if (index + 1) % config.accumulate == 0 or index + 1 == len(train_loader):
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate_at(step, total_steps, config)
                torch.nn.utils.clip_grad_norm_(parameters, config.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

        metrics = evaluate(model, validation_loader, device)
        entry = {
            "epoch": epoch,
            "train_loss": running / max(len(train_loader), 1),
            "seconds": round(time.time() - started, 1),
            **{key: round(float(value), 6) for key, value in metrics.items()},
        }
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(json.dumps(entry))

        current = metrics.get(VALIDATION_METRIC, float("nan"))
        improved = current == current and current > best["epitope_auprc"]
        # A validation split that is one-class, or small enough to make average
        # precision undefined, leaves `current` NaN for every epoch. Selecting only on
        # an improvement would then write no checkpoint at all, and the arm would fail
        # at its own evaluation step after training successfully - a silent hole in the
        # results table rather than a visible failure. Always leave a checkpoint behind.
        if improved or not (run_dir / "best.pt").exists():
            if improved:
                best = {"epoch": epoch, **{k: float(v) for k, v in metrics.items()}}
            else:
                print(
                    f"epoch {epoch}: validation {VALIDATION_METRIC} is undefined; "
                    "saving this epoch so a checkpoint exists, selection unchanged"
                )
            torch.save(
                {
                    "model": model.state_dict(),
                    "encoder": model.encoder.state_dict(),
                    "config": asdict(config),
                    "validation": best if improved else {"epoch": epoch, "selected": False},
                },
                run_dir / "best.pt",
            )
        if improved:
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                print(f"early stop at epoch {epoch}")
                break

    (run_dir / "best.json").write_text(json.dumps(best, indent=2) + "\n")
    log.close()
    return best


#: Settings that describe *this* evaluation rather than the trained model. The
#: checkpoint's own configuration has to win everywhere else, since rebuilding a
#: different architecture would fail to load its weights, but any of these taken from
#: the checkpoint silently ignores what the caller asked for.
EVALUATION_FIELDS = (
    "data_root",
    "limit_eval",
    "num_workers",
    "device",
    "cohort",
    "label_policy",
    "rsa_threshold",
    "pdb_disjoint_validation",
)


def evaluation_config(saved: RunConfig, current: RunConfig) -> RunConfig:
    """Merge a checkpoint's configuration with the one this evaluation asked for.

    Model-defining settings come from ``saved``; everything in
    :data:`EVALUATION_FIELDS` comes from ``current``. Getting this wrong is invisible:
    dropping ``rsa_threshold`` made the RSA-filtered and unfiltered scores come out
    identical while both files stayed perfectly well-formed.
    """
    overrides = {name: getattr(current, name) for name in EVALUATION_FIELDS}
    # The checkpoint supplies the weights here, so a fresh initialisation must not.
    overrides["pretrained_encoder"] = None
    overrides["random_atomic_config"] = None
    return replace(saved, **overrides)


def evaluate_checkpoint(
    config: RunConfig, checkpoint: str, split: str, out: str | None = None
) -> dict[str, float]:
    """Score a saved checkpoint on a split, reusing the validation threshold.

    With ``out`` the scores are written there. Redirecting stdout instead is fragile:
    any diagnostic a dependency prints lands inside the file and the result is silently
    unparseable, which is how a smoke run produced valid metrics in a corrupt file.
    """
    device = resolve_device(config.device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = evaluation_config(RunConfig(**state["config"]), config)
    model = build_model(config).to(device)
    model.load_state_dict(state["model"])
    threshold = state["validation"]["epitope_threshold"]
    contact_threshold = state["validation"]["contact_threshold"]
    loader = build_loader(config, split, shuffle=False)
    metrics = evaluate(model, loader, device, threshold, contact_threshold)
    rendered = json.dumps({key: round(float(value), 6) for key, value in metrics.items()}, indent=2)
    if out:
        Path(out).write_text(rendered + "\n")
    print(rendered)
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", help="frozen example IDs by release split")
    parser.add_argument("--data-root", required=True, help="downloaded release root")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--encoder-layers", type=int, default=4)
    parser.add_argument("--head-layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epitope-weight", type=float, default=1.0)
    parser.add_argument("--contact-weight", type=float, default=1.0)
    parser.add_argument("--contact-pos-weight", type=float, default=50.0)
    parser.add_argument("--label-policy", choices=["observed", "strict"], default="observed")
    parser.add_argument("--use-augmentation", action="store_true")
    parser.add_argument("--no-plm", dest="use_plm", action="store_false")
    parser.add_argument("--no-cdr", dest="use_cdr", action="store_false")
    parser.add_argument("--pdb-disjoint-validation", action="store_true")
    parser.add_argument(
        "--pretrained-encoder", help="supervised encoder or atomic export with sibling config.json"
    )
    parser.add_argument(
        "--random-atomic-config",
        help="run directory supplying architecture for the matched random control",
    )
    parser.add_argument(
        "--esm-only", action="store_true", help="use only frozen ESM features as residue inputs"
    )
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument(
        "--surface-cache", help="cached partner surfaces; enables the fused surface branch"
    )
    parser.add_argument(
        "--rsa-threshold",
        type=float,
        help="score only antigen residues at or above this RSA, as the SurfBind paper does (0.15)",
    )
    parser.add_argument(
        "--pretrained-surface", help="a pretraining state.pt whose surface_encoder rows to load"
    )
    parser.add_argument(
        "--branches",
        choices=["atomic", "surface", "atomic+surface"],
        default="atomic",
        help="which representation feeds the head: surface is the paper's method, "
        "atomic+surface adds ours",
    )
    parser.add_argument(
        "--atom-pooling",
        choices=["mean", "attention"],
        default="mean",
        help="how atom embeddings reduce to a residue; attention biases by exposure",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-eval", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--eval-checkpoint", help="score this checkpoint instead of training")
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--eval-out", help="write the scores here instead of relying on stdout")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    fields = {key: value for key, value in vars(args).items() if key in RunConfig.__annotations__}
    config = RunConfig(**fields)
    if args.eval_checkpoint:
        evaluate_checkpoint(config, args.eval_checkpoint, args.eval_split, args.eval_out)
    else:
        train(config)


if __name__ == "__main__":
    main()
