"""End-to-end checks: one batch through the whole model, and that it actually learns."""

import dataclasses
import json
import math
from pathlib import Path

import pytest
import torch
from conftest import TEST_CONFIG, TEST_SURFACE, build_batch, build_sample

from pretrain.data.collate import collate
from pretrain.data.reader import ChainRecord
from pretrain.model import DualEncoderPretrainer
from pretrain.train import Trainer, digest_inputs, learning_rate_at

EXPECTED_TERMS = (
    "total",
    "contrastive",
    "reconstruct",
    "quantization",
    "reconstruct_code",
    "reconstruct_geometry",
    "reconstruct_curvature",
    "reconstruct_chemistry",
    "vq_perplexity",
    "alignment_accuracy",
)


def test_forward_produces_every_term_and_all_are_finite():
    """A full forward pass must report each objective separately and finitely."""
    torch.manual_seed(0)
    batch = build_batch(2)
    model = DualEncoderPretrainer(TEST_CONFIG, chemistry_channels=2)
    values = model(batch, torch.Generator().manual_seed(0)).detached()
    for name in EXPECTED_TERMS:
        assert name in values, name
        assert math.isfinite(values[name]), name


def test_forward_runs_under_autocast_on_every_supported_precision():
    """A full step must survive mixed precision, which is how every GPU run executes.

    Autocast leaves ``LayerNorm`` output in float32 while the linear layers emit
    reduced precision, so any accumulator allocated from the wrong operand raises
    ``index_add_(): self and source must have the same scalar type``. CPU autocast
    reproduces that mismatch exactly, so this runs everywhere instead of only where a
    GPU is present -- the gap that let a float32-only test suite pass while the
    configured default precision crashed at the first step.
    """
    for dtype in (torch.bfloat16, torch.float16):
        torch.manual_seed(0)
        batch = build_batch(2)
        model = DualEncoderPretrainer(TEST_CONFIG, chemistry_channels=2)
        with torch.autocast("cpu", dtype=dtype):
            record = model(batch, torch.Generator().manual_seed(0))
        assert math.isfinite(float(record.total.detach())), dtype
        record.total.backward()
        grads = [p.grad for p in model.atomic_encoder.parameters() if p.grad is not None]
        assert grads, f"no gradient reached the atomic encoder under {dtype}"
        assert all(torch.isfinite(g).all() for g in grads), dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_forward_runs_on_cuda_under_the_configured_default_precision():
    """The shipped default precision must work on the device the run will use."""
    from pretrain.train import autocast_dtype

    device = torch.device("cuda")
    dtype = autocast_dtype(TEST_CONFIG, device)
    torch.manual_seed(0)
    batch = build_batch(2).to(device)
    model = DualEncoderPretrainer(TEST_CONFIG, chemistry_channels=2).to(device)
    with torch.autocast("cuda", dtype=dtype):
        record = model(batch, torch.Generator().manual_seed(0))
    assert math.isfinite(float(record.total.detach()))


def test_initial_losses_sit_at_their_chance_values():
    """At initialisation each objective must read as uninformative, not as learned.

    Contrastive starts near ``log M`` and code classification near ``log K``; the
    alignment diagnostic starts near ``1/M``. A run that starts far from these is
    mis-scaled before a single step.
    """
    torch.manual_seed(0)
    batch = build_batch(2)
    model = DualEncoderPretrainer(TEST_CONFIG, chemistry_channels=2)
    values = model(batch, torch.Generator().manual_seed(0)).detached()

    patches = batch.total_patches
    assert values["contrastive"] == pytest.approx(math.log(patches), rel=0.25)
    assert values["reconstruct_code"] == pytest.approx(
        math.log(TEST_CONFIG.codebook_size), rel=0.35
    )
    assert values["alignment_accuracy"] < 10.0 / patches


def test_gradients_reach_the_atomic_encoder():
    """The whole point: surface supervision must flow back into the kept encoder."""
    torch.manual_seed(0)
    batch = build_batch(2)
    model = DualEncoderPretrainer(TEST_CONFIG, chemistry_channels=2)
    model(batch, torch.Generator().manual_seed(0)).total.backward()

    total = 0.0
    for name, parameter in model.atomic_encoder.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        total += float(parameter.grad.pow(2).sum())
    assert total > 0.0


def test_reconstruction_alone_trains_the_atomic_encoder():
    """Objective B by itself must reach the atomic encoder.

    With objective A and the quantiser switched off, the only path from the loss to the
    atomic encoder runs through the region embeddings the decoder rebuilds masked
    patches from. A non-zero gradient proves the atoms-to-surface operator is wired up.
    """
    torch.manual_seed(0)
    config = dataclasses.replace(TEST_CONFIG, lambda_contrastive=0.0, lambda_vq=0.0)
    batch = build_batch(2)
    model = DualEncoderPretrainer(config, chemistry_channels=2)
    model(batch, torch.Generator().manual_seed(0)).total.backward()
    total = sum(
        float(p.grad.pow(2).sum()) for p in model.atomic_encoder.parameters() if p.grad is not None
    )
    assert total > 0.0


def test_total_loss_decreases_on_memorizable_data():
    """The specification's smoke test: the loss must fall over about twenty steps.

    One fixed batch is optimised repeatedly, so a correct model must be able to
    memorise it. A loss that fails to fall here means the objective and the optimiser
    are not connected, whatever the individual unit tests say.
    """
    torch.manual_seed(0)
    batch = build_batch(2)
    config = dataclasses.replace(TEST_CONFIG, learning_rate=3.0e-3)
    model = DualEncoderPretrainer(config, chemistry_channels=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    generator = torch.Generator().manual_seed(0)

    history = []
    for _ in range(20):
        optimizer.zero_grad(set_to_none=True)
        record = model(batch, generator)
        record.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        history.append(float(record.total.detach()))

    assert history[-1] < history[0], history
    assert sum(history[-5:]) / 5 < sum(history[:5]) / 5, history


def test_batching_does_not_change_a_chain_s_residue_features():
    """A chain's exported rows must not depend on what else shares its batch."""
    torch.manual_seed(0)
    model = DualEncoderPretrainer(TEST_CONFIG, chemistry_channels=2).eval()
    first = build_sample(seed=1)
    alone = collate([first])
    together = collate([first, build_sample(seed=2)])
    with torch.no_grad():
        single = model.residue_features(alone)
        paired = model.residue_features(together)[: alone.total_residues]
    torch.testing.assert_close(single, paired, atol=1e-5, rtol=1e-4)


def test_model_rejects_a_chemistry_width_mismatch():
    """A batch whose chemistry width differs from the model's must fail loudly."""
    batch = build_batch(1)
    model = DualEncoderPretrainer(TEST_CONFIG, chemistry_channels=3)
    with pytest.raises(ValueError, match="chemistry channels"):
        model(batch, torch.Generator().manual_seed(0))


def test_learning_rate_schedule_warms_up_then_decays():
    """Linear warmup to the peak, cosine decay to zero at ``max_steps``."""
    config = dataclasses.replace(TEST_CONFIG, warmup_steps=10, max_steps=100)
    assert learning_rate_at(0, config) == pytest.approx(config.learning_rate / 10)
    assert learning_rate_at(9, config) == pytest.approx(config.learning_rate)
    assert learning_rate_at(55, config) < config.learning_rate
    assert learning_rate_at(99, config) == pytest.approx(0.0, abs=1e-6)
    rising = [learning_rate_at(step, config) for step in range(10)]
    assert rising == sorted(rising)
    falling = [learning_rate_at(step, config) for step in range(10, 100, 10)]
    assert falling == sorted(falling, reverse=True)


# --------------------------------------------------------------------------------------
# the trainer's run-directory discipline
# --------------------------------------------------------------------------------------


def trainer_records(count: int = 4) -> list[ChainRecord]:
    """Chain records that are never read; the trainer only hashes them in these tests."""
    return [
        ChainRecord(
            chain_id=f"c{index}",
            split="train",
            release_root=Path("/nonexistent"),
            graph_ref={"shard": "s.tar", "member": "m", "sha256": f"{index:064d}"},
            metadata_ref={"shard": "s.tar", "member": "m", "sha256": f"{index:064d}"},
        )
        for index in range(count)
    ]


def build_trainer(out: Path, resume: bool = False) -> Trainer:
    """A trainer over placeholder records, on CPU."""
    return Trainer(
        out=out,
        config=TEST_CONFIG,
        surface_config=TEST_SURFACE,
        train_records=trainer_records(),
        validation_records=[],
        device=torch.device("cpu"),
        resume=resume,
    )


def test_trainer_refuses_to_overwrite_an_existing_run(tmp_path):
    """``--out`` must not already exist, so prior results are safe."""
    out = tmp_path / "run"
    out.mkdir()
    with pytest.raises(FileExistsError):
        build_trainer(out)


def test_trainer_refuses_to_resume_without_state(tmp_path):
    """Resuming a directory with no saved state raises rather than starting fresh."""
    out = tmp_path / "run"
    out.mkdir()
    with pytest.raises(ValueError, match="Cannot resume"):
        build_trainer(out, resume=True)


def test_trainer_writes_its_provenance_sidecars(tmp_path):
    """A run records its configuration, feature width, status and input digests."""
    out = tmp_path / "run"
    build_trainer(out).write_sidecars("running")

    config = json.loads((out / "config.json").read_text())
    assert config["status"] == "running"
    assert config["feature_dim"] == TEST_CONFIG.feature_dim
    assert config["pretrain_config"]["seed"] == TEST_CONFIG.seed
    assert config["train_chains"] == 4

    names = {line.split("  ")[1] for line in (out / "inputs.sha256").read_text().splitlines()}
    assert names == {"chains", "chain_count", "config", "source"}


def test_input_digest_changes_with_the_data_and_the_configuration():
    """Two runs claiming the same digest must really have seen the same inputs."""
    base = digest_inputs(trainer_records(4), TEST_CONFIG)
    more = digest_inputs(trainer_records(5), TEST_CONFIG)
    other = digest_inputs(trainer_records(4), dataclasses.replace(TEST_CONFIG, seed=999))

    assert base["chains"] != more["chains"]
    assert base["config"] != other["config"]
    assert base["source"] == more["source"]


def test_save_and_resume_restores_the_exact_state(tmp_path):
    """A resumed trainer continues from the saved step with identical weights."""
    out = tmp_path / "run"
    trainer = build_trainer(out)
    trainer.step_batch(build_batch(2))
    trainer.step, trainer.epoch, trainer.steps_this_epoch = 7, 2, 3
    trainer.save("interrupted")

    resumed = build_trainer(out, resume=True)
    assert (resumed.step, resumed.epoch, resumed.steps_this_epoch) == (7, 2, 3)
    for before, after in zip(
        trainer.model.state_dict().values(),
        resumed.model.state_dict().values(),
        strict=True,
    ):
        torch.testing.assert_close(before, after)


def test_saved_model_file_is_the_export_subset(tmp_path):
    """``model.pt`` must hold only what export loads."""
    out = tmp_path / "run"
    build_trainer(out).save("running")
    state = torch.load(out / "model.pt", weights_only=True)
    assert all(name.startswith(("atomic_encoder.", "export_head.")) for name in state)
    assert len(state) < len(torch.load(out / "state.pt", weights_only=False)["model"])


def test_a_training_step_changes_the_weights(tmp_path):
    """One optimiser step must actually move the atomic encoder."""
    trainer = build_trainer(tmp_path / "run")
    before = trainer.model.atomic_encoder.element_embedding.weight.detach().clone()
    metrics = trainer.step_batch(build_batch(2))
    after = trainer.model.atomic_encoder.element_embedding.weight.detach()
    assert not torch.allclose(before, after)
    assert math.isfinite(metrics["total"])
    assert metrics["grad_norm"] > 0.0
    components = ("atomic_encoder", "surface_encoder", "quantizer", "decoder")
    component_squared = sum(metrics[f"grad_norm_{name}"] ** 2 for name in components)
    assert math.sqrt(component_squared) == pytest.approx(metrics["grad_norm"], rel=1e-5)
    for name in components:
        assert metrics[f"grad_norm_{name}"] > 0
        assert metrics[f"parameter_norm_{name}"] > 0
    assert metrics["gradient_clip_scale"] == pytest.approx(
        min(1.0, trainer.config.grad_clip / (metrics["grad_norm"] + 1e-6))
    )
    assert 1 <= metrics["active_codes"] <= trainer.config.codebook_size
    assert 1 / trainer.config.codebook_size <= metrics["dominant_code_fraction"] <= 1


def test_resume_rejects_changed_worker_count(tmp_path):
    trainer = build_trainer(tmp_path / "run")
    trainer.save("interrupted")
    with pytest.raises(ValueError, match="Resume contract"):
        Trainer(
            trainer.out,
            TEST_CONFIG,
            TEST_SURFACE,
            trainer_records(),
            [],
            torch.device("cpu"),
            workers=1,
            resume=True,
        )


def test_resume_removes_uncheckpointed_metrics(tmp_path):
    trainer = build_trainer(tmp_path / "run")
    trainer.step = 2
    trainer.save("interrupted")
    trainer.log({"step": 2, "total": 1.0})
    trainer.log({"step": 3, "total": 0.9})
    build_trainer(trainer.out, resume=True)
    rows = [json.loads(line) for line in (trainer.out / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [2]


def test_export_has_no_untrained_projection():
    from pretrain.encoders.atomic import AtomicEncoder

    model = DualEncoderPretrainer(TEST_CONFIG, chemistry_channels=2)
    batch = build_batch(2)
    expected = AtomicEncoder.pool_residues(model.atomic_encoder(batch), batch)
    torch.testing.assert_close(model.residue_features(batch), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_resume_next_update_matches(tmp_path):
    def trainer(path, resume=False):
        return Trainer(
            path,
            dataclasses.replace(TEST_CONFIG, amp_dtype="float32"),
            TEST_SURFACE,
            trainer_records(),
            [],
            torch.device("cuda"),
            workers=0,
            resume=resume,
        )

    original = trainer(tmp_path / "run")
    batch = build_batch(2)
    original.step_batch(batch)
    original.step = 1
    original.save("interrupted")
    resumed = trainer(original.out, resume=True)
    assert torch.equal(original.mask_generator.get_state(), resumed.mask_generator.get_state())
    for a, b in zip(original.model.parameters(), resumed.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    expected = original.step_batch(batch)
    actual = resumed.step_batch(batch)
    assert actual["total"] == pytest.approx(expected["total"], rel=1e-5)
    for a, b in zip(original.model.parameters(), resumed.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
