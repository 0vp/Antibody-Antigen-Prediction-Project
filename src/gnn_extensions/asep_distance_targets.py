"""Separate bound-CA distance-bin supervision for the frozen inner TRAIN IDs.

No task model is called. Coordinates are discarded after target construction;
the input surface cache is never modified. CA distance bins differ from AsEP's
binary any-heavy-atom contact labels and provide an auxiliary geometry objective.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import PDBParser
from scipy.spatial.distance import cdist

from .asep_data import sha256
from .asep_surface_data import align_partner


BOUNDARIES = np.asarray([4.5, 8., 16., 32.], dtype=np.float64)


def prepare(root: Path):
    output = root / "data/processed/asep_inner_ca_distance_targets.pt"
    manifest_path = root / "results/asep_inner_ca_distance_manifest.json"
    if output.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to replace existing auxiliary supervision")
    split_path = root / "results/asep_inner_antigen_split.json"
    cache_path = root / "data/processed/asep_surface.pt"
    archive_path = root / "data/raw/asep_archive/asepv1.2.0/structures.tar.gz"
    raw_root = root / "data/raw/asep_curated/asepv1.2.0/asepv1_interim_graphs"
    split = json.loads(split_path.read_text())["split"]
    requested = set(split["train"])
    bundle = torch.load(cache_path, map_location="cpu", weights_only=False)
    if requested & (set(split["val"]) | set(bundle["split"]["val"]) | set(bundle["split"]["test"])):
        raise ValueError("Auxiliary target cohort is not strictly inner TRAIN")
    samples = {sample["id"]: sample for sample in bundle["samples"]}
    if not requested <= set(bundle["split"]["train"]):
        raise ValueError("Inner TRAIN contains IDs outside the original training pool")
    targets, rows = {}, []
    parser = PDBParser(QUIET=True)
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            identifier = Path(member.name).stem
            if not member.isfile() or identifier not in requested:
                continue
            if identifier in targets:
                raise ValueError("Duplicate requested structure")
            text = archive.extractfile(member).read()
            model = parser.get_structure(identifier, io.StringIO(text.decode("utf8")))[0]
            raw_path = raw_root / f"{identifier}.pt"
            raw = torch.load(raw_path, map_location="cpu", weights_only=False)
            sample = samples[identifier]
            coordinates, alignment_errors = {}, {}
            for partner, key in (("ab", "b"), ("ag", "g")):
                _, _, ca = align_partner(model, raw, partner, len(sample[f"x_{key}"]))
                existing = sample[f"node_pos_{key}"].double().numpy()
                delta = (ca - ca.mean(0)) - (existing - existing.mean(0))
                error = float(np.abs(delta).max())
                if error > 1e-4:
                    raise ValueError(f"Residue coordinates/order differ beyond translation: {identifier}/{partner}/{error}")
                coordinates[partner] = ca
                alignment_errors[partner] = error
            distances = cdist(coordinates["ab"], coordinates["ag"])
            if not np.isfinite(distances).all():
                raise ValueError("Nonfinite native CA distance")
            target = np.digitize(distances, BOUNDARIES, right=False).astype(np.uint8)
            targets[identifier] = torch.from_numpy(target)
            rows.append({"id": identifier, "shape": list(target.shape),
                         "class_counts": np.bincount(target.ravel(), minlength=5).tolist(),
                         "translation_invariant_node_alignment_max_abs_angstrom": alignment_errors,
                         "raw_graph_sha256": sha256(raw_path), "pdb_member_sha256": hashlib.sha256(text).hexdigest()})
            if len(targets) % 100 == 0:
                print("auxiliary TRAIN targets", len(targets), "/", len(requested), flush=True)
    if set(targets) != requested:
        raise ValueError(f"Incomplete auxiliary target cohort: {sorted(requested - set(targets))}")
    provenance = {"protocol": "Separate auxiliary native bound-CA distance-bin labels for frozen inner TRAIN only; no task models or predictions",
                  "policy": "All898innerTRAIN IDs only. No inner validation, official validation/test, or fresh temporal IDs. Never append these labels or raw cross-partner geometry to model inputs.",
                  "target_schema": "targets[id] uint8[Nb,Ng], row0-index antibody CDR node, column-index antigen surface node; coordinates absent",
                  "bin_boundaries_angstrom": BOUNDARIES.tolist(),
                  "bin_intervals": ["[0,4.5)", "[4.5,8)", "[8,16)", "[16,32)", "[32,infinity)"],
                  "label_distinction": "CA-to-CA distance classes provide auxiliary geometry supervision; they are not the binary any-heavy-atom 0<distance<4.5A binding/contact labels used for task evaluation.",
                  "alignment": "Exact existing align_partner() mapping from raw SEQRES/masks to original bound PDB CA nodes. Each partner checked against cached node_pos after removing translation, tolerance1e-4A; no centering before cross-distance labels.",
                  "source_sha256": {"inner_split": sha256(split_path), "surface_cache": sha256(cache_path),
                                    "structure_archive": sha256(archive_path), "target_module": sha256(Path(__file__)),
                                    "alignment_module": sha256(Path(__file__).with_name("asep_surface_data.py"))},
                  "count": len(targets), "training_ids": split["train"], "complexes": rows}
    torch.save({"targets": targets, "source": provenance}, output)
    provenance["cache_sha256"] = sha256(output)
    manifest_path.write_text(json.dumps(provenance, indent=2), encoding="utf8")
    print("saved", output, "targets", len(targets), "sha256", provenance["cache_sha256"], flush=True)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    torch.set_num_threads(2)
    prepare(args.root.resolve())


if __name__ == "__main__":
    main()
