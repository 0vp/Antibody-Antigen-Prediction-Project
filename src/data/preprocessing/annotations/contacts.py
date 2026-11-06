"""Experimental heavy-atom contacts, with explicit uncertainty masks."""

import numpy as np
from scipy.spatial import cKDTree


def contact_labels(antibody: dict, antigen: dict, cutoff: float = 4.0) -> dict:
    pairs = set()
    for i, js in enumerate(
        cKDTree(antibody["positions"]).query_ball_tree(cKDTree(antigen["positions"]), cutoff)
    ):
        for j in js:
            pairs.add((int(antibody["atom_to_residue"][i]), int(antigen["atom_to_residue"][j])))
    contacts = (
        np.asarray(sorted(pairs), dtype=np.int32).T if pairs else np.empty((2, 0), dtype=np.int32)
    )
    labels = np.zeros(len(antigen["residues"]), dtype=bool)
    if contacts.size:
        labels[contacts[1]] = True
    ab_complete = all(r["heavy_complete"] for r in antibody["residues"])
    chain_positions = {}
    for residue in antibody["residues"]:
        chain_positions.setdefault(residue["chain_id"], set()).add(residue["label_seq_id"])
    internal_complete = all(len(p) == max(p) - min(p) + 1 for p in chain_positions.values())
    ab_complete = ab_complete and internal_complete
    ag_complete = np.asarray([r["heavy_complete"] for r in antigen["residues"]])
    # Observed positives are certain; absent atoms can make negatives uncertain.
    strict = labels | (ag_complete & ab_complete)
    return {
        "contact_pairs": contacts,
        "epitope_labels": labels,
        "strict_label_mask": strict,
        "observed_residue_mask": np.ones(len(labels), dtype=bool),
        "antibody_heavy_complete": np.array(ab_complete),
        "antibody_internal_sequence_complete": np.array(internal_complete),
        "strict_mask_has_negatives": np.array(bool(np.any(strict & ~labels))),
        "antigen_heavy_complete": ag_complete,
    }
