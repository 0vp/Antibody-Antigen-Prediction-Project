"""Recover annotation/CIF chain aliases only with validated sequence correspondence."""

from collections import defaultdict

from data.preprocessing.structures.sequences import full_sequences


def compatible_sequence(expected: str, actual: str) -> bool:
    """Validate an existing chain name without rejecting unknown monomers."""
    return len(expected) == len(actual) and all(
        a == b or a == "X" or b == "X" for a, b in zip(expected, actual, strict=True)
    )


def resolve_roles(block, row: dict):
    actual = full_sequences(block)
    desired = []
    for role in ["H", "L"]:
        chain = row[role + "chain"]
        if chain and chain != "+":
            desired.append(("antibody", chain, row[role + "seq_expected"]))
    antigen_sequences = row["agexpectedseqs"].split("/")
    annotated = list(zip(row["agchains"].split("/"), row["agtypes"].split("/"), strict=True))
    if len(antigen_sequences) != len(annotated):
        raise ValueError("Antigen sequence/chain annotation count mismatch")
    desired.extend(
        ("antigen", chain, sequence)
        for (chain, kind), sequence in zip(annotated, antigen_sequences, strict=True)
        if kind == "PROTEIN"
    )
    assigned = {}
    used = set()
    pending = []
    ambiguous = []
    # Preserve sequence-valid named anchors before attempting any aliases.
    for role, name, expected in desired:
        if (
            name in actual
            and compatible_sequence(expected, actual[name]["sequence"])
            and name not in used
        ):
            assigned[name] = name
            used.add(name)
        else:
            pending.append((role, name, expected))
    groups = defaultdict(list)
    for role, name, expected in pending:
        groups[(role, expected)].append(name)
    for (role, expected), names in groups.items():
        candidates = sorted(
            c for c, m in actual.items() if c not in used and m["sequence"] == expected
        )
        if len(candidates) != len(names):
            raise ValueError(
                f"Unresolved/ambiguous {role} chain aliases {names}; "
                f"exact sequence candidates {candidates}"
            )
        if len(names) > 1:
            ambiguous.append(
                {
                    "role": role,
                    "annotated": sorted(names),
                    "actual": candidates,
                    "mapping": "set-level only; identical sequences",
                }
            )
        for name, chain in zip(sorted(names), candidates, strict=True):
            assigned[name] = chain
            used.add(chain)
    roles = {
        role: [assigned[name] for r, name, _ in desired if r == role]
        for role in ["antibody", "antigen"]
    }
    if set(roles["antibody"]) & set(roles["antigen"]):
        raise ValueError("Partner chains overlap")
    return roles, {
        "aliases": assigned,
        "ambiguous_identical_chain_sets": ambiguous,
        "policy": (
            "named anchors: equal length and compatible known residues (X unknown); "
            "aliases: exact full sequence and bijective candidate sets; identical-sequence "
            "set permutations are provenance only, not unique individual correspondences"
        ),
    }
