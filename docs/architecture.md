# Team architecture and November 10 scope

## Module ownership

| Area | Module | Responsibility |
| --- | --- | --- |
| A | `data`, `graphs` | Acquisition, filtering, splits, structure parsing, atom graphs, labels |
| B | `models` | Atomic encoder and residue pooling; consume graph contract |
| Interaction-head owner | `models`, `evaluation` | Partner-conditioned head, losses, metrics |
| Shared | `training` | Dataset batching, training orchestration, integration |

Use separate files for encoders and heads to reduce merge conflicts. Coordinate changes to
`graphs/schema.py`, `pyproject.toml`, and `uv.lock`. Create feature branches such as
`codex/data-preprocessing`, `codex/atomic-encoder`, and `codex/interaction-head`.
This layout supports parallel development; model implementations are not included yet.

## Shared contract (v1 draft)

`graphs.schema` defines NumPy-based `ProteinGraph`, `ResidueKey`, and
`ComplexExample`. Model code may convert these arrays to Torch/PyG at its boundary;
preprocessing does not import a model framework. Encoders consume each partner graph
independently and pool atoms using `atom_to_residue`. Heads consume residue embeddings.
The embedding width belongs to model configuration, not the dataset schema.

Positions are Angstrom coordinates, graph indices are zero-based, and edges are directed.
Covalent and nonbonded spatial edges have separate relation IDs. An antibody graph can
contain heavy and light chains; an antigen graph can contain multiple antigen chains.
No observed intermolecular contacts belong in encoder input edges. Contact labels are
sparse positive residue pairs, with antibody rows and antigen columns. Epitope labels
index the antigen's resolved residue table. Missing residues are excluded, not negative.
Keep `label_asym_id`, `label_seq_id`, author numbering and insertion codes distinct.
The mmCIF polymer position is 1-based and must be verified against the polymer sequence
before using it to index PLM embeddings. Do not assume PDB residue numbering is contiguous.

This is a draft integration boundary, not a claim that full preprocessing is implemented.
Node chemistry features, bond perception, sequence sidecars, serialization, and batching
still need implementation and agreement. The current validation checks shapes and bounds.

## External artifacts

Use `PROJECT_DATA_ROOT` (each teammate chooses an existing storage directory):

- `raw/sabdab2/0.2.0/`: verified archive, provenance and extracted release; leave unchanged.
- `processed/sabdab2/0.2.0/`: future filtered tables, sequence mappings, split manifests.
- `graphs/sabdab2/0.2.0/`: future graph artifacts, separated by preprocessing config/version.
- `embeddings/`, `checkpoints/`, `runs/`: later modeling work.

Store relative artifact paths and stable example IDs in manifests, not the local SSD path.
Record filters, source version, feature settings, seeds and schema version alongside outputs.
Keep artifacts external and small configuration/manifests in Git. Never have a training run
modify raw files or a published graph version in place. Use direct smoke checks for setup; add tests only when mandatory or requested.

## November 10 acceptance checklist

- [x] Download and verify SAbDab2 v0.2.0; inspect release README and metadata.
- [ ] Identify protein-antigen examples and preserve official `abag_split.csv` membership.
- [ ] Establish a group-aware validation split from training; do not use row-random splitting.
- [ ] Standardize chains, alternate conformers and missing atoms with an explicit filter log.
- [ ] Construct separate heavy-atom graphs with chemical bonds and spatial neighbors.
- [ ] Align resolved residues with full sequences and retain missing-residue masks.
- [ ] Generate experimental contact/epitope labels with the proposals' 4 Angstrom definition.
- [ ] Validate and export a small real-data batch that teammates can load independently.

AlphaFold prediction generation and large PDB-REDO pretraining downloads are outside this
initial setup. They can be added later without changing the raw SAbDab2 release.
