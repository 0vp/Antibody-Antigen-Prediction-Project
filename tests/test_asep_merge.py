"""Confirmation result integrity checks without model fits or predictions."""
import copy
import hashlib
import json

import pytest

from gnn_extensions import asep_merge as merger


def dump(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf8")
    return path


@pytest.fixture
def files(tmp_path):
    config = dict(variants=["baseline", "graph_fusion"], seeds=[7, 19], epochs=12,
                  dim=64, features="plm", train_limit=0, val_limit=0, batch_size=8,
                  lr=.001, weight_decay=.001, eval_every=2, contact_weight=.25,
                  dice_weight=.5, count_weight=.1, ranking_weight=1., temperature=.2,
                  batched=True, surface=True)
    hashes = {name: merger._digest(path) for name, path in {
        "src/gnn_extensions/asep_experiment.py": merger.engine.__file__,
        "results/asep_sequence_groups.json": merger.engine.ROOT / "results/asep_sequence_groups.json",
    }.items()}
    frozen = dict(config, hashes=hashes, seed_shards=[0, 1])
    protocol = dump(tmp_path / "protocol.json", frozen)
    shards = []
    for index, seed in enumerate(config["seeds"]):
        runs = []
        for variant in reversed(config["variants"]):
            gain = .1 if variant == "graph_fusion" else 0.
            value = .3 + index*.02 + gain
            runs.append(dict(variant=variant, seed=seed, params=123, threshold=.2,
                             val=dict(ap=value, per_complex=[dict(id="val1", ap=value)]),
                             test=dict(ap=value, per_complex=[dict(id="test1", ap=value)])))
        shard = dict(protocol="Frozen component benchmark", config=dict(config, phase="confirm", seed_shard=index,
                     output=f"worker-{index}.json", checkpoint_dir=f"worker-{index}"),
                     frozen_protocol_sha256=merger._digest(protocol), hashes=hashes,
                     source={"official_split_method": "epitope_group"},
                     split={"train": ["train1"], "val": ["val1"], "test": ["test1"]}, runs=runs,
                     paired_val_ap={"incorrect_partial_statistic": -99},
                     paired_test_ap={"incorrect_partial_statistic": -99})
        shards.append(dump(tmp_path / f"shard-{index}.json", shard))
    return protocol, shards


def test_complete_merge_orders_frozen_grid_and_recomputes_all_seed_comparisons(files):
    protocol, shards = files
    result = merger.merge_confirmations(protocol, list(reversed(shards)))
    assert [(run["variant"], run["seed"]) for run in result["runs"]] == [
        ("baseline", 7), ("graph_fusion", 7), ("baseline", 19), ("graph_fusion", 19)]
    for name in ("paired_val_ap", "paired_test_ap"):
        assert result[name]["graph_fusion_minus_baseline"]["delta"] == pytest.approx(.1)
        assert "incorrect_partial_statistic" not in result[name]
    assert result["config"]["seed_shard"] is None
    assert "checkpoint_dir" not in result["config"]
    assert result["frozen_protocol_sha256"] == hashlib.sha256(protocol.read_bytes()).hexdigest()
    assert result["merged_from"] == [dict(path=str(path.resolve()), sha256=merger._digest(path))
                                      for path in reversed(shards)]


def test_incomplete_grid_is_rejected(files):
    protocol, shards = files
    with pytest.raises(ValueError, match="Missing frozen confirmation"):
        merger.merge_confirmations(protocol, shards[:1])


def test_duplicate_grid_is_rejected(files):
    protocol, shards = files
    with pytest.raises(ValueError, match="Duplicate confirmation"):
        merger.merge_confirmations(protocol, [*shards, shards[0]])


@pytest.mark.parametrize("mutation,match", [
    (lambda d: d["config"].update(phase="explore"), "not a confirmation"),
    (lambda d: d.update(frozen_protocol_sha256="other"), "different frozen protocol"),
    (lambda d: d["hashes"].update(unfrozen="other"), "source hashes differ"),
    (lambda d: d["config"].update(lr=.05), "configuration differs.*lr"),
    (lambda d: d["config"].update(seed_shard=9), "Shard index was not declared"),
    (lambda d: d["split"].update(train=["different_train"]), "inconsistent split"),
    (lambda d: d["source"].update(official_split_method="other"), "inconsistent source"),
    (lambda d: d.update(protocol="other"), "inconsistent protocol"),
    (lambda d: d["runs"][0].update(variant="unknown"), "outside frozen variant/seed"),
    (lambda d: d["runs"][0].update(seed=7), "contradicts its shard index"),
    (lambda d: d["runs"][0]["test"].update(per_complex=[]), "incomplete or duplicate test"),
    (lambda d: d["runs"][0]["val"].update(per_complex=[dict(id="wrong", ap=.2)]), "incomplete or duplicate val"),
    (lambda d: d["runs"][0]["test"]["per_complex"].append(dict(id="test1", ap=.2)), "incomplete or duplicate test"),
    (lambda d: d["split"].update(test=["val1"]), "cross confirmation split"),
])
def test_tampered_or_incompatible_shard_is_rejected(files, mutation, match):
    protocol, shards = files
    second = json.loads(shards[1].read_text())
    mutation(second)
    dump(shards[1], second)
    with pytest.raises(ValueError, match=match):
        merger.merge_confirmations(protocol, shards)


def test_pairing_implementation_must_match_protocol(files):
    protocol, shards = files
    frozen = json.loads(protocol.read_text())
    frozen["hashes"]["src/gnn_extensions/asep_experiment.py"] = "changed"
    dump(protocol, frozen)
    with pytest.raises(ValueError, match="Current paired-comparison source differs"):
        merger.merge_confirmations(protocol, shards)


def test_empty_input_rejected(files):
    protocol, _ = files
    with pytest.raises(ValueError, match="At least one"):
        merger.merge_confirmations(protocol, [])


def test_full_unsharded_confirmation_is_also_supported(files):
    protocol, shards = files
    first, second = [json.loads(path.read_text()) for path in shards]
    combined = copy.deepcopy(first)
    combined["config"]["seed_shard"] = None
    combined["runs"].extend(second["runs"])
    dump(shards[0], combined)
    assert len(merger.merge_confirmations(protocol, shards[:1])["runs"]) == 4


def test_cli_writes_complete_merge_without_modifying_inputs(files, tmp_path, monkeypatch):
    protocol, shards = files
    originals = {path: path.read_bytes() for path in [protocol, *shards]}
    output = tmp_path / "merged" / "result.json"
    monkeypatch.setattr("sys.argv", ["asep_merge", "--protocol", str(protocol), "--output", str(output),
                                    *[str(path) for path in shards]])
    merger.main()
    result = json.loads(output.read_text())
    assert len(result["runs"]) == 4
    assert result["config"]["output"] == str(output.resolve())
    assert {path: path.read_bytes() for path in originals} == originals
    assert not list(output.parent.glob("*.tmp"))


def test_cli_cannot_overwrite_protocol_or_input_shard(files, monkeypatch):
    protocol, shards = files
    monkeypatch.setattr("sys.argv", ["asep_merge", "--protocol", str(protocol), "--output", str(protocol),
                                    *[str(path) for path in shards]])
    with pytest.raises(ValueError, match="cannot overwrite"):
        merger.main()
