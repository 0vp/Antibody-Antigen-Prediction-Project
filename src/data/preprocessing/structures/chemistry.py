"""Pinned chemical templates from the wwPDB/RCSB Chemical Component Dictionary."""

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import gemmi

STANDARD = (
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL SEC PYL MSE"
).split()


def column(block, name):
    return [v if v in (".", "?") else gemmi.cif.as_string(v) for v in block.find_values(name)]


def prepare_templates(root: Path) -> Path:
    directory = root / "raw/chemistry/ccd"
    directory.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        path = directory / f"{name}.cif"
        if not path.exists():
            temp = path.with_suffix(".part")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    f"https://files.rcsb.org/ligands/download/{name}.cif",
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            gemmi.cif.read_file(str(temp)).sole_block()
            temp.replace(path)
        return name, hashlib.sha256(path.read_bytes()).hexdigest()

    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(pool.map(fetch, STANDARD))
    (directory / "manifest.json").write_text(
        json.dumps(
            {"source": "https://files.rcsb.org/ligands/download/", "sha256": hashes}, indent=2
        )
        + "\n"
    )
    return directory


@lru_cache(maxsize=4)
def load_templates(directory: Path) -> dict:
    result = {}
    for name in STANDARD:
        b = gemmi.cif.read_file(str(directory / f"{name}.cif")).sole_block()
        names = column(b, "_chem_comp_atom.atom_id")
        elements = column(b, "_chem_comp_atom.type_symbol")
        charges = column(b, "_chem_comp_atom.charge")
        aromatic = column(b, "_chem_comp_atom.pdbx_aromatic_flag")
        atoms = {
            a: {"element": e, "charge": int(q), "aromatic": r == "Y"}
            for a, e, q, r in zip(names, elements, charges, aromatic, strict=True)
            if e not in ("H", "D")
        }
        bonds = list(
            zip(
                column(b, "_chem_comp_bond.atom_id_1"),
                column(b, "_chem_comp_bond.atom_id_2"),
                column(b, "_chem_comp_bond.value_order"),
                strict=True,
            )
        )
        result[name] = {"atoms": atoms, "bonds": bonds}
    return result
