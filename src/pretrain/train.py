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
import signal
import time
from collections.abc import Iterator
from dataclasses import asdict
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


def batches(dataset: PretrainChains, config: PretrainConfig, workers: int) -> Iterator:
    """Build a dataloader over the dataset for one epoch."""
    return DataLoader(
        dataset,
        batch_size=config.graphs_per_batch,
        num_workers=workers,
        collate_fn=collate,
        drop_last=True,
        persistent_workers=False,
    )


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
        if resume:
            self.load_state()

    # -- persistence -------------------------------------------------------------------

    def write_sidecars(self, status: str) -> None:
        """Record the configuration, provenance and input digests."""
        (self.out / CONFIG_FILE).write_text(
            json.dumps(
                {
                    "status": status,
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
        digests = digest_inputs(self.train_records, self.config)
        (self.out / DIGEST_FILE).write_text(
            "".join(f"{value}  {name}\n" for name, value in sorted(digests.items()))
        )

    def save(self, status: str) -> None:
        """Write the exported weights, the resumable state and the sidecars."""
        torch.save(self.model.export_state(), self.out / MODEL_FILE)
        torch.save(
            {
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
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.mask_generator.set_state(state["mask_generator"])
        self.step = int(state["step"])
        self.epoch = int(state["epoch"])
        self.steps_this_epoch = int(state["steps_this_epoch"])
        print(f"resumed at step {self.step}, epoch {self.epoch}", flush=True)

    def log(self, record: dict) -> None:
        """Append one metrics record."""
        with (self.out / METRICS_FILE).open("a") as stream:
            stream.write(json.dumps(record) + "\n")

    # -- optimisation ------------------------------------------------------------------

    def step_batch(self, batch) -> dict[str, float]:
        """Run and apply one optimisation step; return its metrics."""
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate_at(self.step, self.config)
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
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        metrics = record.detached()
        metrics["grad_norm"] = float(norm)
        metrics["learning_rate"] = self.optimizer.param_groups[0]["lr"]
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
        for batch in batches(dataset, self.config, self.workers):
            record = self.model(batch.to(self.device), generator).detached()
            for name, value in record.items():
                totals[name] = totals.get(name, 0.0) + value
            seen += 1
            if seen >= max_batches:
                break
        self.model.train()
        return {f"val_{name}": value / max(seen, 1) for name, value in totals.items()}

    def run(self, validate_every: int = 0, validation_batches: int = 8) -> None:
        """Train until ``max_steps``, checkpointing and honouring preemption.

        The run directory's status moves from ``running`` to ``complete`` only after
        ``max_steps`` is reached; an interrupted run is left marked ``interrupted`` so
        a later reader cannot mistake it for a finished one.
        """
        self.model.train()
        self.save("running")
        start = time.monotonic()
        with Interruption() as interruption:
            while self.step < self.config.max_steps:
                dataset = PretrainChains(
                    self.train_records, self.config, self.surface_config, epoch=self.epoch
                )
                skip = self.steps_this_epoch
                for index, batch in enumerate(batches(dataset, self.config, self.workers)):
                    # Replay this epoch's order and drop what the previous run consumed.
                    if index < skip:
                        continue
                    metrics = self.step_batch(batch)
                    self.step += 1
                    self.steps_this_epoch = index + 1
                    if self.step % self.config.log_every == 0:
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
                            print(f"step {self.step} validation {scores}", flush=True)
                    if self.step % self.config.checkpoint_every == 0:
                        self.save("running")
                    if interruption.requested or self.step >= self.config.max_steps:
                        break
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
