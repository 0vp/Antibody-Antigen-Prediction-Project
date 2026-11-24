"""Relative solvent accessibility, for the surface filter the SurfBind paper evaluates under.

SurfBind scores only antigen residues above a 15% RSA threshold, following Cia et al. and
da Silva et al., so a number computed over every scored residue is not comparable to one
of theirs. This module supplies the filter.

    RSA(i) = ASA(i) / MaxASA(residue type of i)

``ASA`` is this release's ``residue_sasa``: whole-residue, heavy atoms only, computed on
the **isolated** partner. Isolated is the point - RSA taken from the complex would find
the epitope buried under the antibody and would invert the label being predicted.

Four reasons our filtered population will not match the paper's exactly, recorded because
quoting a number beside theirs without them would overstate the comparison:

* The threshold predates the table below. epitope3D's 15% cites Rost and Sander 1994,
  whose maxima run 5 to 20% smaller than Tien's, so 15% of a Tien maximum excludes
  strictly more residues than the original cut did.
* This release computes ASA with FreeSASA's Shrake-Rupley integration; Tien et al.
  derived their maxima with DSSP, i.e. the Lee-Richards analytic surface. The two agree
  to about a percent, which only matters for residues sitting near the threshold.
* Atom radii here are pinned per element (C 1.70, N 1.55, O 1.52, S 1.80, Se 1.90)
  rather than DSSP's set.
* Glycans, ligands and solvent are not graph nodes, so a glycosylated antigen residue
  reads as more exposed here than in a calculation that kept them. Viral glycoproteins
  are common in this benchmark, and neither source paper states what it did.
"""

from __future__ import annotations

import numpy as np

#: Tien et al. 2013, "Maximum Allowed Solvent Accessibilities of Residues in Proteins",
#: PLOS ONE 8(11):e80635, Table 1, **Theoretical (ALLOWED)** column, in square Angstroms.
#: Whole-residue, backbone plus side chain, which is what ``residue_sasa`` also holds -
#: glycine's 104 is backbone-only exposure and is the tell that a table is whole-residue.
#:
#: Tien's own recommendation is this column: it enumerates the allowed Ramachandran
#: region rather than assuming the extended conformation, so unlike Rose or Miller it is
#: a genuine upper bound and RSA stays inside [0, 1].
MAX_ASA_TIEN_THEORETICAL: dict[str, float] = {
    "ALA": 129.0,
    "ARG": 274.0,
    "ASN": 195.0,
    "ASP": 193.0,
    "CYS": 167.0,
    "GLN": 225.0,
    "GLU": 223.0,
    "GLY": 104.0,
    "HIS": 224.0,
    "ILE": 197.0,
    "LEU": 201.0,
    "LYS": 236.0,
    "MET": 224.0,
    "PHE": 240.0,
    "PRO": 159.0,
    "SER": 155.0,
    "THR": 172.0,
    "TRP": 285.0,
    "TYR": 263.0,
    "VAL": 174.0,
}

#: The threshold SurfBind evaluates under.
SURFACE_RSA_THRESHOLD = 0.15


def relative_accessibility(residue_sasa: np.ndarray, residue_names: list[str]) -> np.ndarray:
    """Per-residue RSA as a fraction, ``nan`` where the residue type has no maximum.

    Input: ``[R]`` absolute SASA in square Angstroms and the residue three-letter names
    in the same order. Output: ``[R]`` float32.

    A non-standard residue - a modified amino acid, or anything outside the canonical
    twenty - returns ``nan`` rather than silently normalising by a fabricated maximum.
    Callers decide whether an unknown residue is scored; :func:`surface_mask` keeps it,
    since excluding residues we merely failed to look up would bias the evaluation set.
    """
    sasa = np.asarray(residue_sasa, dtype=np.float64)
    if sasa.shape != (len(residue_names),):
        raise ValueError(f"residue_sasa has shape {sasa.shape}, expected ({len(residue_names)},)")
    maxima = np.array(
        [MAX_ASA_TIEN_THEORETICAL.get(str(name).upper(), np.nan) for name in residue_names],
        dtype=np.float64,
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return (sasa / maxima).astype(np.float32)


def surface_mask(
    residue_sasa: np.ndarray,
    residue_names: list[str],
    threshold: float = SURFACE_RSA_THRESHOLD,
) -> np.ndarray:
    """Residues at or above ``threshold`` RSA, with unknown residue types kept.

    Output: ``[R]`` boolean. Note this is a different and much stricter thing than the
    release's own ``surface_mask`` field, which is simply ``residue_sasa > 0``.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be a fraction in [0, 1], got {threshold}")
    rsa = relative_accessibility(residue_sasa, residue_names)
    return np.where(np.isnan(rsa), True, rsa >= threshold)
