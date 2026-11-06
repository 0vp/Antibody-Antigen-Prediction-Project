"""Observed polymer parsing with explicit sequence identity and coherent altlocs."""

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import gemmi
import numpy as np

from data.preprocessing.structures.chemistry import column

AA = dict(
    zip(
        "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
        "ARNDCQEGHILKMFPSTWYV",
        strict=True,
    )
) | {"SEC": "U", "PYL": "O", "MSE": "M"}


def parse_partner(block, author_chains: list[str], templates: dict, atom_columns=None) -> dict:
    """Extract a partner without repairs; mappings refer to complete polymer sequences."""
    fields = [
        "group_PDB",
        "type_symbol",
        "label_atom_id",
        "label_alt_id",
        "label_comp_id",
        "label_asym_id",
        "label_entity_id",
        "label_seq_id",
        "pdbx_PDB_ins_code",
        "Cartn_x",
        "Cartn_y",
        "Cartn_z",
        "occupancy",
        "B_iso_or_equiv",
        "auth_seq_id",
        "auth_asym_id",
        "pdbx_PDB_model_num",
    ]
    cols = (
        atom_columns
        if atom_columns is not None
        else {f: column(block, "_atom_site." + f) for f in fields}
    )
    if not cols["group_PDB"]:
        raise ValueError("No atom records")
    first = cols["pdbx_PDB_model_num"][0]
    groups = defaultdict(list)
    for i in range(len(cols["group_PDB"])):
        if cols["pdbx_PDB_model_num"][i] != first or cols["auth_asym_id"][i] not in author_chains:
            continue
        if cols["type_symbol"][i] in ("H", "D") or cols["label_seq_id"][i] in (".", "?"):
            continue
        if float(cols["occupancy"][i]) <= 0:
            continue
        key = (cols["label_asym_id"][i], int(cols["label_seq_id"][i]))
        groups[key].append(i)
    sequences = dict(
        zip(
            column(block, "_entity_poly.entity_id"),
            column(block, "_entity_poly.pdbx_seq_one_letter_code"),
            strict=True,
        )
    )
    sequences = {
        k: "".join(
            AA.get(token[1:-1], "X") if token.startswith("(") else token.upper()
            for token in re.findall(r"\([^)]*\)|[A-Za-z]", v)
        )
        for k, v in sequences.items()
    }
    positions = []
    elements = []
    atom_names = []
    atom_res = []
    charge = []
    aromatic = []
    bf = []
    occupancy = []
    residues = []
    selected = []
    chains = {}
    warnings = []
    order = sorted(
        groups, key=lambda k: (author_chains.index(cols["auth_asym_id"][groups[k][0]]), k[0], k[1])
    )
    for key in order:
        ids = groups[key]
        alternatives = sorted(set(cols["label_alt_id"][i] for i in ids) - {".", "?"})
        chosen = (
            min(
                alternatives,
                key=lambda a: (
                    -sum(float(cols["occupancy"][i]) for i in ids if cols["label_alt_id"][i] == a),
                    a,
                ),
            )
            if alternatives
            else "."
        )
        ids = [i for i in ids if cols["label_alt_id"][i] in (".", "?", chosen)]
        names = [cols["label_atom_id"][i] for i in ids]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate atom names after alternate selection: {key}")
        i = ids[0]
        comp = cols["label_comp_id"][i]
        if any(cols["label_comp_id"][j] != comp for j in ids) or comp not in templates:
            raise ValueError(f"Unsupported or microheterogeneous residue: {key} {comp}")
        seq = sequences[cols["label_entity_id"][i]]
        pos = key[1] - 1
        if pos < 0 or pos >= len(seq) or seq[pos] != AA[comp]:
            raise ValueError(f"Sequence mismatch: {key} {comp}")
        label_chain = key[0]
        author = cols["auth_asym_id"][i]
        chains[label_chain] = {
            "author_chain_id": author,
            "sequence": seq,
            "entity_id": cols["label_entity_id"][i],
        }
        expected = set(templates[comp]["atoms"]) - {"OXT"}
        complete = expected.issubset(names)
        rid = len(residues)
        residues.append(
            {
                "chain_id": label_chain,
                "author_chain_id": author,
                "label_seq_id": key[1],
                "sequence_index": pos,
                "auth_seq_id": cols["auth_seq_id"][i],
                "insertion_code": cols["pdbx_PDB_ins_code"][i],
                "name": comp,
                "one_letter": AA[comp],
                "altloc": chosen,
                "heavy_complete": complete,
                "backbone_complete": {"N", "CA", "C", "O"}.issubset(names),
            }
        )
        for i in ids:
            name = cols["label_atom_id"][i]
            chemistry = templates[comp]["atoms"].get(name)
            if chemistry is None:
                raise ValueError(f"Unknown template atom {comp}:{name}")
            element = cols["type_symbol"][i]
            if chemistry["element"].upper() != element.upper():
                raise ValueError("Element/template mismatch")
            positions.append([float(cols[f][i]) for f in ["Cartn_x", "Cartn_y", "Cartn_z"]])
            elements.append(gemmi.Element(element).atomic_number)
            atom_names.append(name)
            atom_res.append(rid)
            charge.append(chemistry["charge"])
            aromatic.append(chemistry["aromatic"])
            bf.append(float(cols["B_iso_or_equiv"][i]))
            occupancy.append(float(cols["occupancy"][i]))
            selected.append(i)
    if not residues:
        raise ValueError("Partner has no supported resolved atoms")
    if set(author_chains) - {r["author_chain_id"] for r in residues}:
        raise ValueError("Annotated chain not found")
    xyz = np.asarray(positions, dtype=np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError("Non-finite coordinates")
    atom_lookup = {
        (residues[r]["chain_id"], residues[r]["label_seq_id"], str(name)): i
        for i, (r, name) in enumerate(zip(atom_res, atom_names, strict=True))
    }
    for chain_id, meta in chains.items():
        inverse = [-1] * len(meta["sequence"])
        for residue_index, residue in enumerate(residues):
            if residue["chain_id"] == chain_id:
                inverse[residue["sequence_index"]] = residue_index
        meta["sequence_to_residue"] = inverse
        meta["sequence_id"] = hashlib.sha256(meta["sequence"].encode()).hexdigest()
    explicit_links = []
    ignored_links = []
    link_types = column(block, "_struct_conn.conn_type_id")
    for link_index, kind in enumerate(link_types):
        endpoints = []
        for partner_index in (1, 2):
            prefix = f"_struct_conn.ptnr{partner_index}_"
            values = {
                field: column(block, prefix + field)
                for field in ["label_asym_id", "label_seq_id", "label_atom_id", "symmetry"]
            }
            try:
                symmetry = values["symmetry"][link_index] if values["symmetry"] else "."
                key = (
                    values["label_asym_id"][link_index],
                    int(values["label_seq_id"][link_index]),
                    values["label_atom_id"][link_index],
                )
                endpoint = atom_lookup.get(key) if symmetry in ("1_555", ".", "?") else None
                altlocs = column(block, f"_struct_conn.pdbx_ptnr{partner_index}_label_alt_id")
                if not altlocs:
                    altlocs = column(block, prefix + "label_alt_id")
                specified_altloc = altlocs[link_index] if altlocs else "."
                if endpoint is not None and specified_altloc not in (".", "?"):
                    selected_altloc = cols["label_alt_id"][selected[endpoint]]
                    if selected_altloc != specified_altloc:
                        endpoint = None
                endpoints.append(endpoint)
            except (ValueError, IndexError):
                endpoints.append(None)
        if kind in ("disulf", "covale") and None not in endpoints:
            explicit_links.append((int(endpoints[0]), int(endpoints[1]), kind))
        else:
            ignored_links.append(
                {
                    "index": link_index,
                    "type": kind,
                    "reason": (
                        "unsupported type, external/missing endpoint, "
                        "nonidentity symmetry, or incompatible altloc"
                    ),
                }
            )
    return {
        "positions": xyz,
        "atomic_numbers": np.asarray(elements, dtype=np.int16),
        "atom_names": np.asarray(atom_names),
        "atom_to_residue": np.asarray(atom_res, dtype=np.int32),
        "formal_charge": np.asarray(charge, dtype=np.int8),
        "aromatic": np.asarray(aromatic, dtype=bool),
        "experimental_b_factor": np.asarray(bf, dtype=np.float32),
        "occupancy": np.asarray(occupancy, dtype=np.float32),
        "residues": residues,
        "chains": chains,
        "warnings": warnings,
        "explicit_links": explicit_links,
        "ignored_links": ignored_links,
    }


def read_block(path: Path):
    return gemmi.cif.read_file(str(path)).sole_block()
