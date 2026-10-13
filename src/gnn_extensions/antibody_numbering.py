"""Martin numbering plus the exact AbM CDR ranges used by AsEP.

AsEP Appendix A.3 specifies Martin-numbered AbDb structures; its source
``asep/utils/utils.py`` applies AbM ranges to numeric residue identifiers,
including every insertion at a numeric CDR position. This differs from
SAbDab2's published IMGT CDRs and from ordinary Chothia CDR boundaries.

Optional dependency: anarcii==2.0.8 (CPU, no HMMER binary needed).
"""
from __future__ import annotations

from collections.abc import Sequence

import torch


ABM_RANGES = {"H": ((26, 35), (50, 58), (95, 102)),
              "L": ((24, 34), (50, 56), (89, 97))}


def is_abm_cdr(number: int, chain: str) -> bool:
    if chain not in ABM_RANGES:
        raise ValueError("Chain role must be H or L")
    return any(lower <= number <= upper for lower, upper in ABM_RANGES[chain])


def martin_full_sequence_mask(sequence: str, result: dict, chain: str) -> torch.Tensor:
    """Map non-gap numbered residues to full sequence positions without guessing."""
    if result.get("error") or result.get("scheme") != "martin":
        raise ValueError("Successful Martin numbering is required")
    expected_chain = result.get("chain_type")
    if expected_chain not in ({"H"} if chain == "H" else {"K", "L"}):
        raise ValueError("Numbered chain type does not match its paired antibody role")
    residues = [(key, aa) for key, aa in result["numbering"] if aa != "-"]
    start = int(result["query_start"])
    end = start + len(residues)
    if start < 0 or end > len(sequence) or "".join(aa for _, aa in residues) != sequence[start:end]:
        raise ValueError("Numbered domain does not match the original full sequence")
    if int(result["query_end"]) != end - 1:
        raise ValueError("Numbering domain endpoint is inconsistent")
    mask = torch.zeros(len(sequence), dtype=torch.bool)
    for position, (key, _) in enumerate(residues, start=start):
        mask[position] = is_abm_cdr(int(key[0]), chain)
    if not mask.any():
        raise ValueError("No AbM CDR residues were numbered")
    return mask


def convert_imgt_numbering(numbering: Sequence, chain_type: str) -> list[dict]:
    """Convert authoritative IMGT keys to Martin keys, retaining correspondence.

    This deterministic scheme conversion uses the supplied numbering rather
    than predicting it again. It accepts SAbDab2 segment['numbering'] directly.
    Returned IMGT keys can index the numbered mmCIF; Martin identifiers define
    the AbM selection. Sequence positions are local to the numbered domain.
    """
    if chain_type not in {"H", "K", "L"}:
        raise ValueError("Expected a conventional heavy/kappa/lambda domain")
    from anarcii.output_data_processing.schemes import convert_number_scheme

    normalized = [((int(key[0]), str(key[1]).strip() or " "), str(aa)) for key, aa in numbering]
    old = [(key, aa) for key, aa in normalized if aa != "-"]
    if not old:
        raise ValueError("Empty IMGT numbering")
    result = {"numbering": normalized, "chain_type": chain_type, "score": 0.,
              "query_start": 0, "query_end": len(old)-1, "error": None, "scheme": "imgt"}
    converted = convert_number_scheme({"domain": result}, "martin")["domain"]
    new = [(key, aa) for key, aa in converted["numbering"] if aa != "-"]
    if len(old) != len(new) or [aa for _, aa in old] != [aa for _, aa in new]:
        raise ValueError("Scheme conversion changed the numbered amino acid sequence")
    role = "H" if chain_type == "H" else "L"
    return [{"domain_sequence_index": i, "imgt_key": (int(ki[0]), ki[1].strip()),
             "martin_key": (int(km[0]), km[1].strip()), "amino_acid": aa,
             "is_abm_cdr": is_abm_cdr(int(km[0]), role)}
            for i, ((ki, aa), (km, _)) in enumerate(zip(old, new, strict=True))]


class AsepAntibodyNumberer:
    """Predict Martin numbering for sequences when authoritative keys are absent."""

    def __init__(self, ncpu: int = 2):
        from anarcii import Anarcii
        self.model = Anarcii(cpu=True, ncpu=ncpu, mode="accuracy", batch_size=8, verbose=False)

    def number(self, sequences: dict[str, str]) -> dict:
        self.model.number(sequences)
        return self.model.to_scheme("martin")

    def paired_mask(self, heavy: str, light: str) -> torch.Tensor:
        results = self.number({"H": heavy, "L": light})
        return torch.cat([martin_full_sequence_mask(heavy, results["H"], "H"),
                          martin_full_sequence_mask(light, results["L"], "L")])
