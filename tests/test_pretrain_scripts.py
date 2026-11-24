"""The command-line scripts must at least import, parse and run.

A broken import in a script is invisible to unit tests of the library and only shows up
when a Slurm array of thirty-two tasks fails two seconds after it starts. These tests
load each script as a module and exercise its entry points, so that failure mode is
caught before anything is submitted.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "pretrain"
RELEASE = Path(
    os.environ.get(
        "PRETRAIN_RELEASE",
        Path(os.environ.get("PROJECT_DATA_ROOT", "/nonexistent")) / "releases/v0.1.0",
    )
)
real_release = pytest.mark.skipif(
    not (RELEASE / "manifests/pdb_redo.jsonl").is_file(),
    reason="release not downloaded; set PROJECT_DATA_ROOT or PRETRAIN_RELEASE",
)


def load(name: str):
    """Import a script by path, the way ``python scripts/...`` would."""
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCRIPT_NAMES = (
    "download_pdb_redo",
    "prepare_pretrain_surfaces",
    "pretrain_surface",
    "probe_pretrain",
)


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_script_imports_and_exposes_main(name):
    """Every script must import cleanly and define ``main``."""
    module = load(name)
    assert callable(module.main)


@pytest.mark.parametrize("name", SCRIPT_NAMES)
def test_script_help_parses(name):
    """``--help`` must succeed, proving the argument parser is well formed."""
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / f"{name}.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_precompute_refuses_the_withheld_split(tmp_path):
    """The test split must be unreachable from the precompute entry point too."""
    module = load("prepare_pretrain_surfaces")
    manifest = tmp_path / "manifests/pdb_redo.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("")
    with pytest.raises(ValueError, match="must not read"):
        module.load_records(tmp_path, ("test",))


def test_precompute_resume_state_tolerates_a_truncated_final_line(tmp_path):
    """An interrupted run leaves a half-written line; resume must repair it."""
    module = load("prepare_pretrain_surfaces")
    good = {
        "chain_id": "a:A",
        "split": "train",
        "status": "excluded",
        "reason": "x",
    }
    (tmp_path / "manifest.jsonl").write_text(json.dumps(good) + "\n" + '{"chain_id": "b:A"')
    retained, done = module.resume_state(tmp_path)
    assert done == {"a:A"}
    assert len(retained) == 1
    # The repaired manifest must now be valid JSONL.
    for line in (tmp_path / "manifest.jsonl").read_text().splitlines():
        json.loads(line)


def test_precompute_resume_state_rejects_corruption_mid_file(tmp_path):
    """A corrupt line that is not the last one means real damage, not truncation."""
    module = load("prepare_pretrain_surfaces")
    (tmp_path / "manifest.jsonl").write_text('{"bad"\n{"chain_id": "a:A", "status": "excluded"}\n')
    with pytest.raises(ValueError, match="Corrupted"):
        module.resume_state(tmp_path)


def test_chain_seed_is_shared_between_script_and_library():
    """The script and the loader must derive identical per-chain seeds.

    If these ever diverge, a cached surface and an on-the-fly one would differ for the
    same chain, and nothing else in the pipeline would notice.
    """
    from pretrain.data.reader import chain_seed

    module = load("prepare_pretrain_surfaces")
    for chain in ("108l:A", "1abc:H", "zzz:Z"):
        assert module.chain_seed(chain, 230224) == chain_seed(chain, 230224)


def test_training_cli_rejects_unknown_overrides():
    """``--set`` must reject a typo instead of silently training the default."""
    module = load("pretrain_surface")
    from pretrain.config import PretrainConfig

    base = PretrainConfig()
    assert module.parse_overrides([], base) is base
    changed = module.parse_overrides(["feature_dim=64", "mask_ratio=0.7"], base)
    assert changed.feature_dim == 64
    assert changed.mask_ratio == pytest.approx(0.7)
    with pytest.raises(ValueError, match="Unknown configuration field"):
        module.parse_overrides(["not_a_field=1"], base)
    with pytest.raises(ValueError, match="name=value"):
        module.parse_overrides(["bare"], base)
    with pytest.raises(ValueError, match="Cannot read"):
        module.parse_overrides(["feature_dim=wide"], base)


def test_training_cli_override_still_validates_the_configuration():
    """An override that breaks an invariant must be rejected by the dataclass."""
    module = load("pretrain_surface")
    from pretrain.config import PretrainConfig

    with pytest.raises(ValueError, match="mask_ratio"):
        module.parse_overrides(["mask_ratio=1.5"], PretrainConfig())


@pytest.mark.slow
@real_release
def test_precompute_runs_end_to_end_on_real_chains(tmp_path):
    """Two real chains must flow all the way into a readable cache.

    This is the check that the Slurm array would have failed on: it exercises the real
    script, the real release and the real shard writer.
    """
    out = tmp_path / "cache"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "prepare_pretrain_surfaces.py"),
            "--release",
            str(RELEASE),
            "--out",
            str(out),
            "--splits",
            "validation",
            "--workers",
            "2",
            "--limit",
            "2",
        ],
        capture_output=True,
        text=True,
        timeout=1800,
        env={**os.environ, "PROJECT_DATA_ROOT": str(RELEASE.parents[1])},
    )
    assert result.returncode == 0, result.stdout + result.stderr

    rows = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert all(row["status"] == "complete" for row in rows), rows
    assert (out / "provenance.json").is_file()

    # The cache must be readable through the same join the trainer uses.
    from pretrain.data.reader import read_cache_records

    cached = read_cache_records(out)
    assert set(cached) == {row["chain_id"] for row in rows}
