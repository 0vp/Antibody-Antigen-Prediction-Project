"""Launch or resume a surface-conditioned atomic pretraining run.

    source scripts/pretrain/env.sh
    uv run python scripts/pretrain/pretrain_surface.py \
        --release "$PRETRAIN_RELEASE" --cache "$PRETRAIN_CACHE/surfaces-v1" \
        --out "$PRETRAIN_RUNS/pretrain-001"

``--out`` must not already exist, so a run can never overwrite an earlier one's
results. Pass ``--resume`` to continue an interrupted run in place.

Every tunable lives in ``pretrain.config``; the handful of flags here are about *where*
a run reads and writes and *how much* of the machine it may use, never about the model.
Use ``--set name=value`` to override a configuration field explicitly, which is then
recorded verbatim in the run's ``config.json``.
"""

import argparse
import dataclasses
import json
import traceback
from pathlib import Path

import torch

from pretrain.config import PretrainConfig, SurfaceConfig
from pretrain.data.reader import cache_coverage, collect_records
from pretrain.train import Trainer


def parse_overrides(pairs: list[str], config: PretrainConfig) -> PretrainConfig:
    """Apply ``name=value`` overrides, coercing each to its declared field type.

    Raises ``ValueError`` for an unknown field or an uncoercible value, so a typo in a
    launch command fails immediately instead of silently training the default.
    """
    if not pairs:
        return config
    fields = {f.name: f.type for f in dataclasses.fields(config)}
    changes: dict[str, object] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"--set expects name=value, got {pair!r}")
        name, _, raw = pair.partition("=")
        if name not in fields:
            raise ValueError(f"Unknown configuration field {name!r}")
        current = getattr(config, name)
        try:
            changes[name] = type(current)(raw) if not isinstance(current, bool) else raw == "True"
        except ValueError as error:
            raise ValueError(f"Cannot read {raw!r} as {type(current).__name__}: {error}") from None
    return dataclasses.replace(config, **changes)


def main() -> None:
    """Resolve the data, build the trainer and run it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, help="Downloaded release root")
    parser.add_argument("--cache", required=True, help="Surface cache root")
    parser.add_argument("--out", required=True, help="Run directory; must not exist")
    parser.add_argument("--resume", action="store_true", help="Continue an existing run")
    parser.add_argument("--workers", type=int, default=4, help="Dataloader worker processes")
    parser.add_argument("--validate-every", type=int, default=0, help="Steps between validations")
    parser.add_argument("--validation-batches", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.95,
        help="Minimum cached fraction of the train split; below this the run refuses "
        "to start rather than silently training on part of the corpus",
    )
    parser.add_argument(
        "--allow-no-validation",
        action="store_true",
        help="Proceed even when no validation surface is cached; without this a run "
        "that would have no held-out signal at all refuses to start",
    )
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("workers must not be negative")

    config = parse_overrides(args.set, PretrainConfig())
    surface_config = SurfaceConfig()
    release, cache = Path(args.release), Path(args.cache)

    train_records = collect_records(release, cache, ("train",), min_coverage=args.min_coverage)
    try:
        validation_records = collect_records(release, cache, ("validation",))
    except ValueError as error:
        if not args.allow_no_validation:
            raise ValueError(
                f"{error}\n\nNo validation surface is cached, so this run would have no "
                "held-out signal for its entire duration. Validation shards are only "
                "published once a precompute task closes them, so this is expected "
                "while the precompute is still running. Wait for it, or pass "
                "--allow-no-validation to proceed deliberately."
            ) from None
        validation_records = []
        print("no cached validation chains; proceeding without validation", flush=True)

    cached_train, eligible_train = cache_coverage(release, cache, ("train",))
    print(
        json.dumps(
            {
                "train_chains": len(train_records),
                "validation_chains": len(validation_records),
                "train_coverage": round(cached_train / max(eligible_train, 1), 4),
                "train_eligible": eligible_train,
            }
        ),
        flush=True,
    )
    trainer = Trainer(
        out=Path(args.out),
        config=config,
        surface_config=surface_config,
        train_records=train_records,
        validation_records=validation_records,
        device=torch.device(args.device),
        workers=args.workers,
        resume=args.resume,
    )
    print(json.dumps({"out": str(args.out), "device": args.device}), flush=True)
    try:
        trainer.run(validate_every=args.validate_every, validation_batches=args.validation_batches)
    except Exception:
        (Path(args.out) / "failure.json").write_text(
            json.dumps({"error": traceback.format_exc(), "step": trainer.step}, indent=2)
        )
        raise


if __name__ == "__main__":
    main()
