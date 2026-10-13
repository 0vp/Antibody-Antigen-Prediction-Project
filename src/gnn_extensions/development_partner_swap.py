"""Label-blind antibody swaps on DEVELOPMENT only, as a dependence diagnostic.

The donor is the first cyclic sorted ID with a different selected CDR sequence.
The original antigen, feature-cache lookup ID and labels remain fixed. A swapped
antibody is not a verified biological nonbinder; this cannot establish specificity
and is not a checkpoint, architecture or parameter selection procedure.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .confirmation_alignment import AA, node_alignment
from .confirmation_analysis import aggregate_rows, cluster_interval, metric_row
from .external_development import development_samples
from .frozen_confirmation import digest, make_model, prepare_inputs
from .models import load_upstream_encoder

ROOT = Path(__file__).resolve().parents[2]
AB_FIELDS = ("x_b", "onehot_b", "edge_index_b", "node_pos_b", "ab_surface")
VARIANTS = ("baseline", "capacity", "random", "pretrained")
SEEDS = (7, 17, 27)


def cdr_sequence(sample):
    onehot = sample["onehot_b"]
    if (onehot.ndim != 2 or onehot.shape[1] != 20 or not len(onehot)
            or not torch.all((onehot == 0) | (onehot == 1)) or not torch.all(onehot.sum(1) == 1)):
        raise ValueError("Exactly one canonical amino acid per selected antibody CDR node required")
    return "".join(AA[index] for index in onehot.argmax(1).tolist())


def donor_map(samples):
    byid = {sample["id"]: sample for sample in samples}
    if len(byid) != len(samples) or len(samples) < 2:
        raise ValueError("Unique development IDs and at least two antibodies required")
    ids = sorted(byid)
    sequences = {identifier: cdr_sequence(byid[identifier]) for identifier in ids}
    mapping = {}
    for start, identifier in enumerate(ids):
        donor = next((ids[(start+offset) % len(ids)] for offset in range(1, len(ids))
                      if sequences[ids[(start+offset) % len(ids)]] != sequences[identifier]), None)
        if donor is None:
            raise ValueError("No development donor with a different CDR sequence exists")
        mapping[identifier] = donor
    return mapping


def swapped_sample(original, donor):
    if cdr_sequence(original) == cdr_sequence(donor):
        raise ValueError("An identical CDR-sequence donor is not permitted")
    changed = dict(original)
    for key in AB_FIELDS:
        changed[key] = donor[key]
    return changed


def summary(runs, identifiers, groups):
    result = {}
    for variant in VARIANTS:
        selected = [run for run in runs if run["variant"] == variant]
        if len(selected) != 3 or {run["seed"] for run in selected} != set(SEEDS):
            continue
        maps = [{row["id"]: row for row in run["per_complex"]} for run in selected]
        deltas, shifts = {}, {}
        for identifier in identifiers:
            rows = [values[identifier] for values in maps]
            deltas[identifier] = (None if rows[0]["real"]["ap"] is None else
                float(np.mean([row["decoy"]["ap"]-row["real"]["ap"] for row in rows])))
            shifts[identifier] = float(np.mean([row["mean_absolute_probability_shift"] for row in rows]))
        interval = cluster_interval(deltas, identifiers, groups, 5000, 1904, .05, len(VARIANTS))
        seed_deltas = {str(run["seed"]): run["decoy_metrics"]["ap"]-run["real_metrics"]["ap"] for run in selected}
        interval.update(per_seed_ap_delta=seed_deltas, seed_delta_sd=float(np.std(list(seed_deltas.values()), ddof=1)),
                        mean_real_ap=float(np.mean([run["real_metrics"]["ap"] for run in selected])),
                        mean_decoy_ap=float(np.mean([run["decoy_metrics"]["ap"] for run in selected])),
                        mean_absolute_probability_shift=float(np.mean(list(shifts.values()))),
                        per_complex_seed_mean_ap_delta=deltas,
                        per_complex_seed_mean_absolute_probability_shift=shifts)
        result[variant] = interval
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/mpnn_development_partner_swap.json")
    args = parser.parse_args()
    protocol_path = args.output.with_suffix(".protocol.json")
    if args.output.exists() or protocol_path.exists():
        raise FileExistsError("Refusing to replace partner-dependence diagnostic evidence")
    torch.set_num_threads(1)
    artifacts = [ROOT/f"results/mpnn_surface_long_{seed}.json" for seed in SEEDS]
    cache, split_path = ROOT/"data/processed/sabdab_temporal_surface.pt", ROOT/"results/sabdab_temporal_split.json"
    feature_path = ROOT/"data/processed/mpnn_inner_development.pt"
    data_hash, split_hash, feature_hash = digest(cache), digest(split_path), digest(feature_path)
    selections, artifact_hashes = [], {}
    for path, seed in zip(artifacts, SEEDS):
        artifact = json.loads(path.read_text())
        config = artifact["config"]
        expected = {(variant, seed) for variant in VARIANTS}
        observed = [(run["variant"], run["seed"]) for run in artifact["runs"]]
        if (not artifact["complete"] or artifact["external_confirmation_evaluated"] is not False
                or artifact["threads"] != 1 or config["epochs"] != 24 or config["seeds"] != [seed]
                or set(observed) != expected or len(observed) != len(expected)
                or any("test" in run for run in artifact["runs"])):
            raise ValueError("Complete matched four-arm one-thread24epoch development artifacts required")
        if (artifact["external_cache_sha256"] != data_hash or artifact["external_split_sha256"] != split_hash
                or artifact["feature_cache_sha256"] != feature_hash
                or any(digest(ROOT/source) != sha for source, sha in artifact["hashes"].items())):
            raise ValueError("Selected development sources/cohort/features changed")
        artifact_hashes[path.relative_to(ROOT).as_posix()] = digest(path)
        for run in artifact["runs"]:
            if digest(ROOT/run["checkpoint"]) != run["checkpoint_sha256"]:
                raise ValueError("Selected development checkpoint changed")
            selections.append(dict(run=run, dim=config["dim"], artifact=path.relative_to(ROOT).as_posix()))
    split = json.loads(split_path.read_text())
    samples = development_samples(torch.load(cache, map_location="cpu", weights_only=False), split)
    ids = [sample["id"] for sample in samples]
    byid = {sample["id"]: sample for sample in samples}
    donors = donor_map(samples)
    maps_hash = hashlib.sha256(json.dumps(donors, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    feature_payload = torch.load(feature_path, map_location="cpu", weights_only=False)
    features = {"mpnn": dict(features={identifier: feature_payload["features"][identifier] for identifier in ids},
                             alignment={identifier: node_alignment(byid[identifier]) for identifier in ids})}
    upstream = ROOT/"tmp/reference-vqmae/src/models/surfformer_v1.py"
    source_paths = [Path(__file__), upstream]
    source_paths.extend(ROOT/"src/gnn_extensions"/name for name in (
        "confirmation_alignment.py", "confirmation_analysis.py", "frozen_confirmation.py", "mpnn_surface.py",
        "asep_surface_models.py", "asep_surface_batch.py", "asep_batch.py", "models.py", "external_development.py"))
    protocol = dict(protocol="Predeclared DEVELOPMENT-only antibody-dependence diagnostic; not parameter/model selection",
        created_utc=datetime.now(timezone.utc).isoformat(), torch_threads=1,
        development_ids=ids, donor_map=donors, donor_map_sha256=maps_hash,
        donor_rule="First cyclic sortedID with a different canonical selected-CDR sequence; labels/predictions unused",
        antibody_fields_swapped=list(AB_FIELDS), held_fixed="Original antigen, ID, frozen MPNN features, true labels and selected checkpoint/threshold",
        data_cache_sha256=data_hash, split_sha256=split_hash, feature_cache_sha256=feature_hash,
        source_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in source_paths},
        artifact_sha256=artifact_hashes,
        selected_checkpoints=[{key: value["run"][key] for key in ("variant", "seed", "checkpoint", "checkpoint_sha256", "params", "threshold")} for value in selections],
        analysis=dict(metric="decoy minus real macroAP", seeds=list(SEEDS), bootstrap_draws=5000, bootstrap_seed=1904,
                      alpha=.05, family_size=4, exact_sequence_groups=30),
        external_confirmation_evaluated=False,
        caveats=["Swapped antibodies are not experimentally verified nonbinders; donor can recognize the same antigen or epitope.",
                 "Prediction dependence on antibody inputs is not proof of biological specificity or causal relevance.",
                 "All models and thresholds were selected earlier; this diagnostic does not select a variant/checkpoint."])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(json.dumps(protocol, indent=2))
    protocol_hash = digest(protocol_path)
    # No task model is instantiated or evaluated until the donor map, checkpoint
    # identities and full source/cohort hashes above have been saved.
    encoder = load_upstream_encoder(upstream)
    result = dict(protocol=protocol["protocol"], protocol_sha256=protocol_hash, donor_map_sha256=maps_hash,
                  inference_ids=ids, development_complexes=len(ids), external_confirmation_evaluated=False,
                  complete=False, runs=[], summary={})
    for selection in selections:
        run = selection["run"]
        variant = dict(name=run["variant"], family="mpnn", model_variant=run["variant"], model_kwargs={"dim": selection["dim"]},
            adapters=[] if run["variant"] in ("baseline", "capacity") else [dict(cache="mpnn", source_key=run["variant"],
                target_key="mpnn_"+run["variant"], width=129)])
        model = make_model(variant, encoder)
        model.load_state_dict(torch.load(ROOT/run["checkpoint"], map_location="cpu", weights_only=True), strict=True)
        if sum(parameter.numel() for parameter in model.parameters()) != run["params"]:
            raise ValueError("Selected checkpoint parameter count changed")
        model.eval().requires_grad_(False)
        rows, started = [], time.perf_counter()
        saved = {row["id"]: row for row in run["development"]["per_complex"]}
        with torch.inference_mode():
            for sample in samples:
                identifier = sample["id"]
                changed = swapped_sample(sample, byid[donors[identifier]])
                original_input = prepare_inputs(sample, variant, features)
                changed_input = prepare_inputs(changed, variant, features)
                assert changed["id"] == identifier and changed["labels"] is sample["labels"]
                assert torch.equal(original_input["x_g"], changed_input["x_g"])
                if run["variant"] in ("random", "pretrained"):
                    assert torch.equal(original_input[f"mpnn_{run['variant']}"], changed_input[f"mpnn_{run['variant']}"])
                real_p = model(original_input)["node"].sigmoid().cpu().numpy()
                decoy_p = model(changed_input)["node"].sigmoid().cpu().numpy()
                truth = sample["labels"]["y_g"].numpy()
                real = metric_row(identifier, truth, real_p, run["threshold"])
                decoy = metric_row(identifier, truth, decoy_p, run["threshold"])
                saved_delta = float(np.max(np.abs(np.asarray(saved[identifier]["p"])-real_p)))
                if saved_delta > 1e-6:
                    raise RuntimeError("Real-pair probabilities changed from saved development evidence")
                rows.append(dict(id=identifier, donor=donors[identifier], real=real, decoy=decoy,
                                 mean_absolute_probability_shift=float(np.mean(np.abs(real_p-decoy_p))),
                                 max_absolute_probability_shift=float(np.max(np.abs(real_p-decoy_p))),
                                 max_real_probability_delta_vs_saved=saved_delta))
        real_metrics = aggregate_rows([row["real"] for row in rows])
        decoy_metrics = aggregate_rows([row["decoy"] for row in rows])
        result["runs"].append(dict(variant=run["variant"], seed=run["seed"], params=run["params"],
            checkpoint_sha256=run["checkpoint_sha256"], threshold=run["threshold"], real_metrics=real_metrics,
            decoy_metrics=decoy_metrics, per_complex=rows, seconds=time.perf_counter()-started))
        result["summary"] = summary(result["runs"], ids, split["all_id_to_group"])
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
        print(run["variant"], run["seed"], "real AP", round(real_metrics["ap"], 4), "swapped AP", round(decoy_metrics["ap"], 4), flush=True)
    if (digest(protocol_path) != protocol_hash or digest(cache) != data_hash or digest(feature_path) != feature_hash
            or any(digest(ROOT/path) != sha for path, sha in protocol["source_sha256"].items())):
        raise ValueError("Frozen diagnostic inputs changed during inference")
    result["complete"] = True
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
