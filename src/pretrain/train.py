"""The pretraining loop: mixed precision, gradient clipping, deterministic resume.

A run owns one directory and never writes anywhere else. On completion it holds

    model.pt        the exported weights: atomic encoder and export head only
    state.pt        the full training state, for resuming
    config.json     both configurations, provenance, and an honest status string
    inputs.sha256   a digest of every input and every source file that produced it
    metrics.jsonl   one record per logged step

Determinism. Every random choice derives from ``config.seed``: parameter
initialisation, the data order (through ``seed``, epoch and worker id) and the patch
mask (through a generator advanced once per step). A resumed run replays the data order
of its epoch and skips the batches it already consumed, so continuing from step ``n``
sees exactly what an uninterrupted run would have seen.
"""

import hashlib
import json
import os
import signal
import time
import warnings
from collections.abc import Iterator
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType

import torch
from torch.utils.data import DataLoader

from pretrain.config import PretrainConfig, SurfaceConfig
from pretrain.data.collate import collate
from pretrain.data.dataset import PretrainChains
from pretrain.data.reader import ChainRecord
from pretrain.model import DualEncoderPretrainer

#: Files a finished run directory contains.
MODEL_FILE = "model.pt"
STATE_FILE = "state.pt"
CONFIG_FILE = "config.json"
DIGEST_FILE = "inputs.sha256"
METRICS_FILE = "metrics.jsonl"

#: Chemistry channels the surface pipeline produces: hydropathy and hydrogen bonding.
CHEMISTRY_CHANNELS = 2


class Interruption:
    """Latch a termination signal so the loop can checkpoint before exiting.

    Slurm sends ``SIGTERM`` ahead of preemption or the time limit. Raising inside a
    handler would abort mid-step, so the flag is polled at the step boundary instead.
    """

    def __init__(self) -> None:
        self.requested = False
        self._previous: dict[int, object] = {}

    def __enter__(self) -> "Interruption":
        for number in (signal.SIGTERM, signal.SIGINT):
            self._previous[number] = signal.getsignal(number)
            signal.signal(number, self._handle)
        return self

    def __exit__(self, *_) -> None:
        for number, handler in self._previous.items():
            signal.signal(number, handler)

    def _handle(self, number: int, _: FrameType | None) -> None:
        print(f"received {signal.Signals(number).name}; finishing the step", flush=True)
        self.requested = True


def learning_rate_at(step: int, config: PretrainConfig) -> float:
    """Linear warmup then cosine decay, as a plain multiple of ``learning_rate``.

    Input: the zero-based global step. Output: the learning rate for that step. Warmup
    rises from zero over ``warmup_steps``; the cosine then decays to zero at
    ``max_steps``.
    """
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / max(config.warmup_steps, 1)
    span = max(config.max_steps - config.warmup_steps, 1)
    progress = min((step - config.warmup_steps) / span, 1.0)
    cosine = 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * progress)))
    return config.learning_rate * float(cosine)


def digest_inputs(records: list[ChainRecord], config: PretrainConfig) -> dict[str, str]:
    """Hash the run's inputs and the code that will consume them.

    Output: a mapping from name to SHA-256. The chain digest covers every chain
    identifier and the checksum of each artifact it reads, so two runs claiming the
    same digest really did see the same data.
    """
    chains = hashlib.sha256()
    for record in sorted(records, key=lambda r: r.chain_id):
        chains.update(record.chain_id.encode())
        chains.update(record.graph_ref["sha256"].encode())
        chains.update(record.metadata_ref["sha256"].encode())
        if record.surface_ref is not None:
            chains.update(record.surface_ref["sha256"].encode())
    import pretrain

    root = Path(pretrain.__file__).parent
    sources = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        sources.update(path.relative_to(root).as_posix().encode())
        sources.update(hashlib.sha256(path.read_bytes()).digest())
    return {
        "chains": chains.hexdigest(),
        "chain_count": str(len(records)),
        "source": sources.hexdigest(),
        "config": hashlib.sha256(json.dumps(asdict(config), sort_keys=True).encode()).hexdigest(),
    }


def autocast_dtype(config: PretrainConfig, device: torch.device) -> torch.dtype | None:
    """Resolve the configured precision, or ``None`` when autocast is off.

    Falls back to full precision on a device without CUDA, and says so, rather than
    silently running an unsupported autocast.
    """
    if config.amp_dtype == "float32" or device.type != "cuda":
        return None
    if config.amp_dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise ValueError("amp_dtype is bfloat16 but this GPU does not support it")
    return {"bfloat16": torch.bfloat16, "float16": torch.float16}[config.amp_dtype]


def batches(
    dataset: PretrainChains, config: PretrainConfig, workers: int, *, drop_last: bool = True
) -> Iterator:
    """Build a dataloader over the dataset for one epoch."""
    return DataLoader(
        dataset,
        batch_size=config.graphs_per_batch,
        num_workers=workers,
        collate_fn=collate,
        drop_last=drop_last,
        persistent_workers=False,
    )


def atomic_save(payload: dict, path: Path) -> None:
    """Publish a complete checkpoint while retaining the prior file on failure."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class Trainer:
    """Own one run directory and drive the optimisation.

    Construct with a directory that does not yet exist, or with ``resume`` pointing at
    one that does. The two cases are kept separate so a run can never quietly overwrite
    an earlier one's results.
    """

    def __init__(
        self,
        out: Path,
        config: PretrainConfig,
        surface_config: SurfaceConfig,
        train_records: list[ChainRecord],
        validation_records: list[ChainRecord],
        device: torch.device,
        workers: int = 4,
        resume: bool = False,
    ):
        self.out = Path(out)
        self.config = config
        self.surface_config = surface_config
        self.train_records = train_records
        self.validation_records = validation_records
        self.device = device
        self.workers = workers

        if resume:
            if not (self.out / STATE_FILE).is_file():
                raise ValueError(f"Cannot resume: {self.out / STATE_FILE} is missing")
        else:
            # Anti-overwrite rule: a new run must not land on an existing one.
            self.out.mkdir(parents=True, exist_ok=False)

        torch.manual_seed(config.seed)
        self.model = DualEncoderPretrainer(config, CHEMISTRY_CHANNELS).to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.mask_generator = torch.Generator(device="cpu").manual_seed(config.seed)
        self.dtype = autocast_dtype(config, device)
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.dtype == torch.float16)
        self.step = 0
        self.epoch = 0
        self.steps_this_epoch = 0
        self.input_digests = digest_inputs(self.train_records, self.config)
        self.contract = {
            "config": asdict(config),
            "surface_config": asdict(surface_config),
            "train": self.input_digests,
            "validation": digest_inputs(validation_records, config),
            "workers": workers,
        }
        self.best_validation = float("inf")
        if resume:
            self.load_state()

    # -- persistence -------------------------------------------------------------------

    def write_sidecars(self, status: str) -> None:
        """Record the configuration, provenance and input digests."""
        (self.out / CONFIG_FILE).write_text(
            json.dumps(
                {
                    "status": status,
                    "updated_at": datetime.now(UTC).isoformat(),
                    "workers": self.workers,
                    "pretrain_config": asdict(self.config),
                    "surface_config": asdict(self.surface_config),
                    "feature_dim": self.config.feature_dim,
                    "chemistry_channels": CHEMISTRY_CHANNELS,
                    "device": str(self.device),
                    "amp_dtype": str(self.dtype),
                    "train_chains": len(self.train_records),
                    "validation_chains": len(self.validation_records),
                    "step": self.step,
                    "epoch": self.epoch,
                },
                indent=2,
            )
            + "\n"
        )
        digests = self.input_digests
        (self.out / DIGEST_FILE).write_text(
            "".join(f"{value}  {name}\n" for name, value in sorted(digests.items()))
        )

    def save(self, status: str) -> None:
        """Write the exported weights, the resumable state and the sidecars."""
        atomic_save(self.model.export_state(), self.out / MODEL_FILE)
        atomic_save(
            {
                "contract": self.contract,
                "best_validation": self.best_validation,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
                "mask_generator": self.mask_generator.get_state(),
                "step": self.step,
                "epoch": self.epoch,
                "steps_this_epoch": self.steps_this_epoch,
            },
            self.out / STATE_FILE,
        )
        self.write_sidecars(status)

    def load_state(self) -> None:
        """Restore a previous run's exact state."""
        state = torch.load(self.out / STATE_FILE, map_location=self.device, weights_only=False)
        if state.get("contract") != self.contract:
            raise ValueError(
                "Resume contract differs or is missing: verify code, configuration, "
                "train/validation inputs and worker count; use a new run for legacy states."
            )
        self.best_validation = state.get("best_validation", float("inf"))
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.mask_generator.set_state(state["mask_generator"].cpu())
        self.step = int(state["step"])
        self.epoch = int(state["epoch"])
        self.steps_this_epoch = int(state["steps_this_epoch"])
        # Remove metrics newer than the last durable checkpoint before replay.
        metrics_path = self.out / METRICS_FILE
        if metrics_path.exists():
            retained = []
            for line in metrics_path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("step", 0) <= self.step:
                    retained.append(json.dumps(row) + "\n")
            temporary = metrics_path.with_suffix(".tmp")
            temporary.write_text("".join(retained))
            temporary.replace(metrics_path)
        print(f"resumed at step {self.step}, epoch {self.epoch}", flush=True)

    def log(self, record: dict) -> None:
        """Append one metrics record."""
        with (self.out / METRICS_FILE).open("a") as stream:
            stream.write(
                json.dumps({"timestamp": datetime.now(UTC).isoformat(), **record}, allow_nan=False)
                + "\n"
            )

    # -- optimisation ------------------------------------------------------------------

    def step_batch(self, batch) -> dict[str, float]:
        """Run and apply one optimisation step; return its metrics."""
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate_at(self.step, self.config)
        started = time.monotonic()
        self.optimizer.zero_grad(set_to_none=True)
        context = (
            torch.autocast(self.device.type, dtype=self.dtype)
            if self.dtype is not None
            else torch.autocast(self.device.type, enabled=False)
        )
        with context:
            record = self.model(batch.to(self.device), self.mask_generator)
        self.scaler.scale(record.total).backward()
        self.scaler.unscale_(self.optimizer)
        component_metrics = {}
        if self.step == 0 or (self.step + 1) % self.config.log_every == 0:
            for name in ("atomic_encoder", "surface_encoder", "quantizer", "decoder"):
                module = getattr(self.model, name)
                gradients = [
                    p.grad.detach().float().norm()
                    for p in module.parameters()
                    if p.grad is not None
                ]
                component_metrics[f"grad_norm_{name}"] = (
                    float(torch.stack(gradients).norm()) if gradients else 0.0
                )
                component_metrics[f"parameter_norm_{name}"] = float(
                    torch.stack([p.detach().float().norm() for p in module.parameters()]).norm()
                )
        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.grad_clip, error_if_nonfinite=True
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        metrics = record.detached()
        metrics.update(component_metrics)
        metrics["grad_norm"] = float(norm)
        metrics["gradient_clip_scale"] = min(1.0, self.config.grad_clip / (float(norm) + 1e-6))
        metrics["learning_rate"] = self.optimizer.param_groups[0]["lr"]
        metrics["step_seconds"] = time.monotonic() - started
        metrics["graphs_per_second"] = batch.n_chains / metrics["step_seconds"]
        if self.device.type == "cuda":
            metrics["peak_gpu_gib"] = torch.cuda.max_memory_allocated(self.device) / 1024**3
        return metrics

    @torch.no_grad()
    def validate(self, max_batches: int) -> dict[str, float]:
        """Mean loss over a bounded number of validation batches."""
        if not self.validation_records or max_batches < 1:
            return {}
        self.model.eval()
        dataset = PretrainChains(
            self.validation_records, self.config, self.surface_config, shuffle=False
        )
        generator = torch.Generator(device="cpu").manual_seed(self.config.seed)
        totals: dict[str, float] = {}
        seen = 0
        for batch in batches(dataset, self.config, self.workers, drop_last=False):
            record = self.model(batch.to(self.device), generator).detached()
            for name, value in record.items():
                totals[name] = totals.get(name, 0.0) + value
            seen += 1
            if seen >= max_batches:
                break
        self.model.train()
        if not seen:
            raise ValueError("Validation yielded no usable batches")
        scores = {f"val_{name}": value / seen for name, value in totals.items()}
        scores["val_batches"] = seen
        return scores

    def run(self, validate_every: int = 0, validation_batches: int = 8) -> None:
        """Train until ``max_steps``, checkpointing and honouring preemption.

        The run directory's status moves from ``running`` to ``complete`` only after
        ``max_steps`` is reached; an interrupted run is left marked ``interrupted`` so
        a later reader cannot mistake it for a finished one.
        """
        warnings.filterwarnings("error", message="skipping .*", category=UserWarning)
        self.model.train()
        self.save("running")
        if validate_every and self.step == 0:
            self.log({"step": 0, **self.validate(validation_batches)})
        start = time.monotonic()
        with Interruption() as interruption:
            while self.step < self.config.max_steps:
                dataset = PretrainChains(
                    self.train_records, self.config, self.surface_config, epoch=self.epoch
                )
                skip = self.steps_this_epoch
                yielded = 0
                fetch_started = time.monotonic()
                for index, batch in enumerate(batches(dataset, self.config, self.workers)):
                    data_wait = time.monotonic() - fetch_started
                    yielded += 1
                    # Replay this epoch's order and drop what the previous run consumed.
                    if index < skip:
                        fetch_started = time.monotonic()
                        continue
                    metrics = self.step_batch(batch)
                    metrics["data_wait_seconds"] = data_wait
                    self.step += 1
                    self.steps_this_epoch = index + 1
                    if self.step == 1 or self.step % self.config.log_every == 0:
                        metrics.update(
                            step=self.step, epoch=self.epoch, seconds=time.monotonic() - start
                        )
                        self.log(metrics)
                        print(
                            f"step {self.step} loss {metrics['total']:.4f} "
                            f"A {metrics['contrastive']:.3f} B {metrics['reconstruct']:.3f} "
                            f"vq {metrics['quantization']:.3f}",
                            flush=True,
                        )
                    if validate_every and self.step % validate_every == 0:
                        scores = self.validate(validation_batches)
                        if scores:
                            self.log({"step": self.step, **scores})
                            if scores["val_total"] < self.best_validation:
                                self.best_validation = scores["val_total"]
                                atomic_save(self.model.export_state(), self.out / "best-model.pt")
                            print(f"step {self.step} validation {scores}", flush=True)
                    if self.step % self.config.checkpoint_every == 0:
                        self.save("running")
                    if interruption.requested or self.step >= self.config.max_steps:
                        break
                    fetch_started = time.monotonic()
                if not yielded:
                    raise ValueError(
                        "Training yielded no complete batches; check data and batch size"
                    )
                if interruption.requested:
                    self.save("interrupted")
                    print("checkpointed after interruption", flush=True)
                    return
                if self.step >= self.config.max_steps:
                    break
                self.epoch += 1
                self.steps_this_epoch = 0
        self.save("complete")
        print(f"training complete at step {self.step}", flush=True)
