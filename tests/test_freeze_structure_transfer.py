import json

import pytest

from gnn_extensions import freeze_structure_transfer as compiler


def make_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(compiler, "ROOT", tmp_path)
    checkpoint = tmp_path/"checkpoint.pt"
    checkpoint.write_bytes(b"fixed selected checkpoint")
    files = {"dataset_cache_sha256": "data/processed/asep_surface.pt",
             "split_sha256": "results/asep_inner_antigen_split.json",
             "external_split_sha256": "results/sabdab_temporal_split.json",
             "external_cache_sha256": "data/processed/sabdab_temporal_surface.pt",
             "feature_cache_sha256": "data/processed/features.pt"}
    for file in files.values():
        destination = tmp_path/file
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"split": {"train": ["train"], "val": ["val"]}}))
    artifact = dict(complete=True, external_confirmation_evaluated=False,
        config=dict(epochs=24,dim=64,lr=.001,weight_decay=.001,batch_size=8,eval_every=2,
                    variants=["pretrained"],seeds=[7],features="data/processed/features.pt"),
        threads=1, split=dict(train=["train"],val=["val"]),
        **{key:compiler.digest(tmp_path/value) for key,value in files.items()}, hashes={},
        runs=[dict(variant="pretrained", seed=7,
            best_epoch=2, val=dict(ap=.4), history=[dict(epoch=epoch,val_ap=.4 if epoch==2 else .3) for epoch in [1]+list(range(2,25,2))],
            checkpoint="checkpoint.pt", checkpoint_sha256=compiler.digest(checkpoint))])
    path = tmp_path/"artifact.json"
    path.write_text(json.dumps(artifact))
    return path, artifact, checkpoint


def test_freeze_rejects_checkpoint_changed_after_selection(tmp_path, monkeypatch):
    path, artifact, checkpoint = make_artifact(tmp_path, monkeypatch)
    checkpoint.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="checkpoint bytes"):
        compiler.load_selected(path, ["pretrained"], 7, {})


def test_freeze_rejects_nonmaximum_inner_checkpoint(tmp_path, monkeypatch):
    path, artifact, _ = make_artifact(tmp_path, monkeypatch)
    artifact["runs"][0]["best_epoch"] = 1
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="inner-validation rule"):
        compiler.load_selected(path, ["pretrained"], 7, {})


def test_freeze_rejects_duplicate_selected_cells(tmp_path, monkeypatch):
    path, artifact, _ = make_artifact(tmp_path, monkeypatch)
    artifact["runs"].append(artifact["runs"][0])
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="variant-by-seed"):
        compiler.load_selected(path, ["pretrained"], 7, {})


def test_freeze_rejects_truncated_budget_marked_complete(tmp_path, monkeypatch):
    path, artifact, _ = make_artifact(tmp_path, monkeypatch)
    artifact["runs"][0]["history"] = artifact["runs"][0]["history"][:3]
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="entire fixed24-epoch"):
        compiler.load_selected(path, ["pretrained"], 7, {})


def test_freeze_rejects_different_training_settings(tmp_path, monkeypatch):
    path, artifact, _ = make_artifact(tmp_path, monkeypatch)
    artifact["config"]["dim"] = 32
    path.write_text(json.dumps(artifact))
    with pytest.raises(ValueError, match="training settings"):
        compiler.load_selected(path, ["pretrained"], 7, {})
