"""Map release IMGT annotations conservatively to resolved antibody residues."""

import json

import numpy as np


def cdr_annotations(partner: dict, row: dict) -> dict:
    """Use exact unique sequence correspondence; ambiguity stays unknown (-1)."""
    region = np.full(len(partner["residues"]), -1, dtype=np.int8)
    status = {}
    for role, prefix in [("H", "VH"), ("L", "VL")]:
        author = row.get(role + "chain", "")
        if not author or author == "+":
            continue
        text = row.get(prefix + "_numbering_list", "")
        if not text:
            continue
        numbered = json.loads(text)
        numbered_sequence = "".join(item[0] for item in numbered)
        for chain, meta in partner["chains"].items():
            if author not in meta.get("author_chain_ids", [meta["author_chain_id"]]):
                continue
            expected = meta["sequence"]
            start = expected.find(numbered_sequence)
            if start < 0 or expected.find(numbered_sequence, start + 1) >= 0:
                status[chain] = "ambiguous_or_gapped_sequence_correspondence"
                continue
            assigned = 0
            for i, residue in enumerate(partner["residues"]):
                if residue["chain_id"] != chain or residue["author_chain_id"] != author:
                    continue
                offset = residue["sequence_index"] - start
                if 0 <= offset < len(numbered):
                    number = int(numbered[offset][1][0])
                    cdr = 0
                    for index, (low, high) in enumerate([(27, 38), (56, 65), (105, 117)], 1):
                        if low <= number <= high:
                            cdr = index + (0 if role == "H" else 3)
                    region[i] = cdr
                    assigned += 1
            status[chain] = f"exact_unique_mapping:{assigned}"
    return {"cdr_region": region, "cdr_mapping_known": region >= 0, "cdr_mask": region > 0}, status
