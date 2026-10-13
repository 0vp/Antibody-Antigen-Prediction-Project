"""Synthetic protocols, synthetic102 records and tiny models ONLY.

No real external cache, checkpoint, feature cache or confirmation labels are
opened by these tests. The fixture root is a pytest temporary directory.
"""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gnn_extensions.confirmation_alignment import alignment_from_sequence, node_alignment
from gnn_extensions.confirmation_analysis import analyze, cluster_interval, metric_row
from gnn_extensions.frozen_confirmation import (COMMON_SOURCES, claim_attempt, confirmation_samples,
    digest, prepare_inputs, run_confirmation, verify_protocol)


class TinyModel(nn.Module):
    def __init__(self, name, calls, fail_after=None):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.))
        self.name, self.calls, self.fail_after = name, calls, fail_after

    def forward(self, values):
        assert "labels" not in values and "true_contact_edges" not in values
        assert all("labels" not in values[key] for key in ("ab_surface", "ag_surface"))
        assert not self.training and not self.weight.requires_grad and not torch.is_grad_enabled()
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("Synthetic inference failure")
        self.calls.append((self.name, values["id"]))
        return {"node": self.weight*values["x_g"][:, 0]}


def save_protocol(context, protocol=None):
    if protocol is not None:
        context["protocol"] = protocol
    context["path"].write_text(json.dumps(context["protocol"], indent=2))
    context["sha"] = digest(context["path"])


@pytest.fixture
def synthetic(tmp_path):
    identifiers = [f"synthetic_test_{index:03}" for index in range(102)]
    groups = {identifier: f"synthetic_group_{index % 69}" for index, identifier in enumerate(identifiers)}
    groups["synthetic_dev"] = "synthetic_development_group"
    split = {"split": {"dev": ["synthetic_dev"], "test": identifiers}, "all_id_to_group": groups}
    split_path = tmp_path/"split.json"
    split_path.write_text(json.dumps(split))
    samples, feature_rows, receipts = [], {}, {}
    for index, identifier in enumerate(["synthetic_dev"]+identifiers):
        n = 3+index % 2
        y = (torch.arange(n) % 2).float()
        x = torch.zeros(n, 480)
        x[:, 0] = 1-2*y
        sample = {"id": identifier, "x_g": x, "x_b": torch.zeros(2, 512),
                  "onehot_g": F.one_hot(torch.arange(n), 20).float(),
                  "seqpos_g": torch.arange(n)*3+2,
                  "labels": {"y_g": y}, "true_contact_edges": torch.ones(2, 1)}
        for partner, nodes in (("b", 2), ("g", n)):
            sample[f"edge_index_{partner}"] = torch.stack([torch.arange(nodes), torch.arange(nodes).roll(1)])
            sample[f"node_pos_{partner}"] = torch.zeros(nodes, 3)
            sample["ab_surface" if partner == "b" else "ag_surface"] = {
                "pos": torch.zeros(nodes, 3), "normal": torch.ones(nodes, 3),
                "x_native25": torch.zeros(nodes, 25), "owner": torch.arange(nodes),
                "patch_index": torch.tensor([0]), "labels": torch.ones(nodes)}
        samples.append(sample)
        if identifier != "synthetic_dev":
            feature_rows[identifier] = {"graph": -x.clone()}
            receipts[identifier] = node_alignment(sample)
    cache = tmp_path/"data.pt"
    torch.save({"samples": samples}, cache)
    feature = tmp_path/"features.pt"
    torch.save({"features": feature_rows, "provenance": {
        "external_cache_sha256": digest(cache), "external_split_sha256": digest(split_path),
        "alignment": receipts}}, feature)
    source_hashes = {}
    for relative in COMMON_SOURCES:
        path = tmp_path/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Synthetic hash fixture; never imported or executed.\n")
        source_hashes[relative] = digest(path)
    upstream = tmp_path/"upstream.py"
    upstream.write_text("# Synthetic encoder fixture; model constructor is injected.\n")
    variants = [dict(name="baseline", family="surface", model_variant="baseline", model_kwargs={"dim": 4, "heads": 1}, adapters=[]),
                dict(name="candidate", family="surface", model_variant="baseline", model_kwargs={"dim": 4, "heads": 1},
                     adapters=[dict(cache="pst", source_key="graph", target_key="x_g", width=480)])]
    runs = []
    for variant in variants:
        for seed, weight in zip((7, 17, 27), (.9, 1., 1.1)):
            checkpoint = tmp_path/f"{variant['name']}-{seed}.pt"
            torch.save({"weight": torch.tensor(weight)}, checkpoint)
            runs.append(dict(variant=variant["name"], seed=seed, checkpoint={"path": checkpoint.name, "sha256": digest(checkpoint)},
                             threshold=.5, params=1))
    protocol = dict(schema_version=1, created_by="root", frozen=True, frozen_at_utc="2026-01-01T00:00:00+00:00",
        seeds=[7, 17, 27], confirmation_ids=identifiers, expected_confirmation_complexes=102, expected_confirmation_groups=69,
        data_cache={"path": cache.name, "sha256": digest(cache)}, split={"path": split_path.name, "sha256": digest(split_path)},
        upstream_encoder={"path": upstream.name, "sha256": digest(upstream)}, sources=source_hashes,
        feature_caches={"pst": dict(path=feature.name, sha256=digest(feature), container="features", ids="test",
            alignment_path=["provenance", "alignment"], provenance_requirements=[
                dict(path=["provenance", "external_cache_sha256"], equals=digest(cache)),
                dict(path=["provenance", "external_split_sha256"], equals=digest(split_path))])},
        variants=variants, runs=runs, contrasts=[dict(name="candidate_minus_baseline", candidate="candidate", reference="baseline")],
        analysis=dict(metric="ap", bootstrap_draws=5000, bootstrap_seed=1904, alpha=.05, practical_delta=.02),
        output=dict(attempt="attempt.json", predictions="predictions.json", summary="summary.json"))
    context = dict(root=tmp_path, path=tmp_path/"protocol.json", protocol=protocol, split=split,
                   samples=samples, feature_path=feature, calls=[])
    save_protocol(context)
    return context


def execute(context, fail_after=None):
    return run_confirmation(context["path"], context["sha"], context["root"],
        _model_factory=lambda variant, encoder: TinyModel(variant["name"], context["calls"], fail_after))


def test_synthetic_end_to_end_is_test_only_and_one_shot(synthetic):
    result, summary = execute(synthetic)
    assert len(synthetic["calls"]) == 2*3*102
    assert {identifier for _, identifier in synthetic["calls"]} == set(synthetic["protocol"]["confirmation_ids"])
    assert "synthetic_dev" not in {identifier for _, identifier in synthetic["calls"]}
    assert result["complete"] and result["confirmation_evaluated"]
    contrast = summary["contrasts"]["candidate_minus_baseline"]
    assert contrast["delta"] > .02 and contrast["ci95"][0] > 0
    assert contrast["sequence_clusters_total"] == 69
    assert summary["variants"]["candidate"]["summary"]["ap"]["seed_sd"] == 0
    assert json.loads((synthetic["root"]/"attempt.json").read_text())["status"] == "complete"
    with pytest.raises(FileExistsError, match="blocks replay"):
        execute(synthetic)
    assert len(synthetic["calls"]) == 612


@pytest.mark.parametrize("change", ("protocol", "source", "checkpoint", "feature", "data"))
def test_changed_artifact_rejected_before_predictions(synthetic, change):
    p, root = synthetic["protocol"], synthetic["root"]
    if change == "protocol":
        synthetic["path"].write_text(synthetic["path"].read_text()+" ")
    else:
        path = (next(iter(p["sources"])) if change == "source" else
                p["runs"][0]["checkpoint"]["path"] if change == "checkpoint" else
                p["feature_caches"]["pst"]["path"] if change == "feature" else p["data_cache"]["path"])
        with (root/path).open("ab") as stream:
            stream.write(b"changed")
    with pytest.raises(ValueError):
        execute(synthetic)
    assert not synthetic["calls"] and not (root/"attempt.json").exists()


@pytest.mark.parametrize("change", ("partial_grid", "duplicate_grid", "unfrozen", "wrong_creator", "missing_source", "wrong_family"))
def test_invalid_selection_grid_or_root_freeze_rejected(synthetic, change):
    p = copy.deepcopy(synthetic["protocol"])
    if change == "partial_grid":
        p["runs"].pop()
    elif change == "duplicate_grid":
        p["runs"][-1] = p["runs"][0]
    elif change == "unfrozen":
        p["frozen"] = False
    elif change == "wrong_creator":
        p["created_by"] = "candidate_agent"
    elif change == "missing_source":
        p["sources"].pop(next(iter(p["sources"])))
    else:
        p["variants"][0]["family"] = "training_experiment"
    save_protocol(synthetic, p)
    with pytest.raises(ValueError):
        execute(synthetic)
    assert not synthetic["calls"]


def test_development_ids_or_groups_cannot_enter_confirmation(synthetic):
    p = copy.deepcopy(synthetic["protocol"])
    p["confirmation_ids"][0] = "synthetic_dev"
    save_protocol(synthetic, p)
    with pytest.raises(ValueError, match="exact frozen ordered"):
        execute(synthetic)
    assert not synthetic["calls"]


def test_feature_position_alignment_failure_precedes_attempt(synthetic):
    payload = torch.load(synthetic["feature_path"], weights_only=False)
    first = synthetic["protocol"]["confirmation_ids"][0]
    payload["provenance"]["alignment"][first]["seqpos_sha256"] = "0"*64
    torch.save(payload, synthetic["feature_path"])
    synthetic["protocol"]["feature_caches"]["pst"]["sha256"] = digest(synthetic["feature_path"])
    save_protocol(synthetic)
    with pytest.raises(ValueError, match="row alignment"):
        execute(synthetic)
    assert not synthetic["calls"] and not (synthetic["root"]/"attempt.json").exists()


def test_adapter_does_not_modify_baseline_or_supply_labels(synthetic):
    sample = synthetic["samples"][1]
    original = sample["x_g"].clone()
    payload = torch.load(synthetic["feature_path"], weights_only=False)
    caches = {"pst": {"features": payload["features"], "alignment": payload["provenance"]["alignment"]}}
    values = prepare_inputs(sample, synthetic["protocol"]["variants"][1], caches)
    torch.testing.assert_close(sample["x_g"], original, rtol=0, atol=0)
    torch.testing.assert_close(values["x_g"], -original, rtol=0, atol=0)
    assert "labels" not in values and "true_contact_edges" not in values


def test_strict_checkpoint_state_preflight(synthetic):
    first = synthetic["protocol"]["runs"][0]["checkpoint"]
    path = synthetic["root"]/first["path"]
    torch.save({"incorrect_key": torch.tensor(1.)}, path)
    first["sha256"] = digest(path)
    save_protocol(synthetic)
    with pytest.raises(RuntimeError, match="state_dict"):
        execute(synthetic)
    assert not synthetic["calls"] and not (synthetic["root"]/"attempt.json").exists()


def test_failed_attempt_records_partial_progress_and_blocks_replay(synthetic):
    with pytest.raises(RuntimeError, match="Synthetic inference failure"):
        execute(synthetic, fail_after=3)
    receipt = json.loads((synthetic["root"]/"attempt.json").read_text())
    assert receipt["status"] == "failed" and receipt["completed_complexes_current_run"] == 3
    assert receipt["completed_model_runs"] == 0
    with pytest.raises(FileExistsError):
        execute(synthetic)


@pytest.mark.parametrize("change", ("metric", "probability", "threshold", "truth", "grid", "provenance"))
def test_analysis_rejects_tampered_or_incomplete_evidence(synthetic, change):
    result, _ = execute(synthetic)
    bad = copy.deepcopy(result)
    if change == "metric":
        bad["runs"][0]["per_complex"][0]["ap"] += .01
    elif change == "probability":
        bad["runs"][0]["per_complex"][0]["p"][0] = 1.5
    elif change == "threshold":
        bad["runs"][0]["threshold"] = .3
    elif change == "truth":
        bad["runs"][0]["per_complex"][0]["y"][0] = 2
    elif change == "grid":
        bad["runs"].pop()
    else:
        bad["data_cache_sha256"] = "0"*64
    with pytest.raises(ValueError):
        analyze(synthetic["protocol"], bad, synthetic["split"], synthetic["sha"])


def test_cluster_bootstrap_counts_empty_metric_clusters_and_bonferroni():
    ids = ["a", "b", "c"]
    groups = {"a": "one", "b": "one", "c": "empty"}
    result = cluster_interval({"a": .1, "b": .2, "c": None}, ids, groups, 5000, 1904, .05, 4)
    assert result["sequence_clusters_total"] == 2 and result["sequence_clusters_with_defined_metric"] == 1
    assert result["complexes_with_defined_metric"] == 2
    assert result["family_marginal_confidence"] == .9875
    assert result["delta"] == pytest.approx(.15)
    assert result["ci_family"][0] <= result["ci95"][0] <= result["ci95"][1] <= result["ci_family"][1]
    assert metric_row("undefined", [0, 0, 0], [.1, .9, .2], .5)["ap"] is None


def test_alignment_encodes_sequence_and_full_positions():
    sample = {"onehot_g": F.one_hot(torch.tensor([0, 1, 2]), 20).float(), "seqpos_g": torch.tensor([2, 5, 9])}
    assert node_alignment(sample) == alignment_from_sequence("ACD", [2, 5, 9])
    with pytest.raises(ValueError, match="Unique aligned"):
        alignment_from_sequence("ACD", [2, 2, 9])
