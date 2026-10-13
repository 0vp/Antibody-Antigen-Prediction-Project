"""Evidence-grid integrity checks, using JSON-shaped synthetic fixtures only."""
import copy

import pytest

from gnn_extensions.pst_development_summary import ARMS, SEEDS, normalize


def fixtures():
    master = dict(split={"train": ["train"], "val": ["val"]}, hashes={"source": "hash"},
                  dataset_cache_sha256="traincache", external_split_sha256="extsplit",
                  external_development_cache_sha256="devcache", external_development_ids=["dev1", "dev2"])
    shards = []
    references = []
    for seed in SEEDS:
        runs = [dict(variant=arm, seed=seed, params=199723, history=[dict(epoch=24)],
                     initial_state_sha256=f"init{seed}", development={"per_complex": []}) for arm in ARMS]
        shards.append(dict(complete=True, external_confirmation_evaluated=False, master_protocol_sha256="master",
                           split=master["split"], hashes=master["hashes"], config=dict(epochs=24, variants=list(ARMS)),
                           feature_manifest_sha256="features", runs=runs,
                           **{key: value for key, value in master.items() if key not in ("split", "hashes")}))
        references.append(dict(variant="baseline", seed=seed, params=199723, history=[dict(epoch=24)],
                               development={"per_complex": []}))
    strong = dict(complete=True, external_confirmation_evaluated=False, external_cache_sha256="devcache",
                  external_split_sha256="extsplit", inference_ids=["dev1", "dev2"], runs=references)
    return shards, strong, master


def test_complete_grid_normalization_preserves_all_fixed_cells_and_sources():
    shards, strong, master = fixtures()
    original = copy.deepcopy(shards)
    result = normalize(shards, strong, master, "master")
    assert len(result["runs"]) == 12
    assert {run["variant"] for run in result["runs"]} == {*ARMS, "strong_baseline"}
    assert result["external_confirmation_evaluated"] is False
    assert shards == original


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "initialization", "budget", "sources", "confirmation", "cohort"])
def test_invalid_evidence_is_rejected(corruption):
    shards, strong, master = fixtures()
    if corruption == "missing":
        shards[0]["runs"].pop()
    elif corruption == "duplicate":
        shards[0]["runs"].append(copy.deepcopy(shards[0]["runs"][0]))
    elif corruption == "initialization":
        shards[0]["runs"][0]["initial_state_sha256"] = "different"
    elif corruption == "budget":
        strong["runs"][0]["history"][0]["epoch"] = 12
    elif corruption == "sources":
        shards[0]["hashes"] = {"source": "other"}
    elif corruption == "confirmation":
        shards[0]["external_confirmation_evaluated"] = True
    else:
        strong["inference_ids"] = ["confirmation"]
    with pytest.raises(ValueError):
        normalize(shards, strong, master, "master")
