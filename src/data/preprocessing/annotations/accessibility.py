"""Isolated-partner Shrake-Rupley accessibility with explicitly pinned radii."""

import freesasa
import numpy as np

RADII = {6: 1.70, 7: 1.55, 8: 1.52, 16: 1.80, 34: 1.90}


def accessibility(partner: dict) -> dict:
    radii = [RADII[int(z)] for z in partner["atomic_numbers"]]
    params = freesasa.Parameters(
        {"algorithm": freesasa.ShrakeRupley, "probe-radius": 1.4, "n-points": 960, "n-threads": 1}
    )
    result = freesasa.calcCoord(partner["positions"].reshape(-1).tolist(), radii, params)
    atoms = np.asarray([result.atomArea(i) for i in range(len(radii))], dtype=np.float32)
    residues = np.bincount(
        partner["atom_to_residue"], weights=atoms, minlength=len(partner["residues"])
    ).astype(np.float32)
    return {"atom_sasa": atoms, "residue_sasa": residues, "surface_mask": residues > 0}
