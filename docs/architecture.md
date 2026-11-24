# Team architecture and November 10 scope

## Module ownership

| Area | Module | Responsibility |
| --- | --- | --- |
| A | `data`, `graphs` | Acquisition, filtering, splits, structure parsing, atom graphs, labels |
| B | `models` | Atomic encoder and residue pooling; consume graph contract |
| Interaction-head owner | `models`, `evaluation` | Partner-conditioned head, losses, metrics |
| Shared | `training` | Dataset batching, training orchestration, integration |

Use separate files for encoders and heads to reduce merge conflicts. Coordinate changes to
`graphs/schema.py`, `pyproject.toml`, and `uv.lock`. Create feature branches named for the area they touch, such as
`data-preprocessing`, `atomic-encoder`, and `interaction-head`.
This layout supports parallel development. The partner-conditioned interaction head,
its losses, metrics and the training CLI are implemented; see
`docs/models/interaction-head.md` for the run guide. The atomic encoder in
`models/encoder.py` is a small swappable default so the head can be trained end to
end; the encoder owner can replace it without changing the head's interface, which
is a residue embedding tensor per partner. Pretraining on PDB-REDO graphs is not
implemented; the encoder only consumes a checkpoint through `--pretrained-encoder`.

## Data preprocessing

Use `src/data/preprocessing/` for split preparation, structure parsing, annotations,
sequence features, and independent release validation. Its `sabdab2/`, `pdb_redo/`,
`structures/`, `annotations/`, `features/`, and `validation/` packages separate those
responsibilities. `src/graphs/construction.py` builds framework-independent atom graphs;
`src/data/packaging/` owns sharding, readers, allowlisted exports, and publication.

## Shared contract (v1)

`graphs.schema` defines NumPy-based `ProteinGraph`, `ResidueKey`, and
`ComplexExample` as minimal typed views. The complete serialized contract is described
in `src/data/packaging/templates/SCHEMA.md`; `ReleaseReader` returns dictionaries.
Model code may convert these compact NumPy arrays to Torch/PyG at its boundary;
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

The pipeline includes CCD template chemistry, explicit connectivity, conservative disulfide
inference with uncertainty annotations, spatial edges, full-sequence correspondence, CDR
masks, isolated-partner SASA, and frozen ESM-2 baseline embeddings. Observe quality flags
and label masks when selecting examples. No AlphaFold structures, physical conformational
augmentations, or true surface point clouds are present. Model batching and training remain
the model owners' responsibility; batching offsets for atoms and residues differ.

## External artifacts

Use `PROJECT_DATA_ROOT` (each teammate chooses an existing storage directory):

- `raw/sabdab2/0.2.0/`: verified archive, extraction and exact-case source overrides.
- `raw/pdb_redo/snapshot-2026-11-05/`: current coordinate mirror and historical split metadata.
- `releases/<release-id>/`: build artifacts, canonical sharded components, indices and reports.
- `exports/<release-id>/`: independently materialized, validated publication allowlist.
- `checkpoints/`, `runs/`: later modeling work.

Use the shared `source_file(raw, instance)` resolver for SAbDab2. Its logical IDs can differ
only in case, which ordinary paths cannot represent reliably on ExFAT. Output directories
and TAR member prefixes use hashes while manifests preserve exact case-sensitive IDs.

Store relative artifact paths and stable example IDs in manifests, not the local SSD path.
Record filters, source version, feature settings, seeds and schema version alongside outputs.
Keep artifacts external and small configuration/manifests in Git. Never have a training run
modify raw files or a published graph version in place. Use direct smoke checks for setup; add tests only when mandatory or requested.

## November 10 acceptance checklist

- [x] Download and verify SAbDab2 v0.2.0; inspect release README and metadata.
- [x] Identify protein-antigen examples and preserve official `abag_split.csv` membership.
- [x] Establish a group-aware validation split from training; do not use row-random splitting.
- [x] Select observed chains, alternate conformers and supported atoms with explicit provenance.
- [x] Construct separate heavy-atom graphs with chemical bonds and spatial neighbors.
- [x] Align resolved residues with full sequences and retain missing-residue masks.
- [x] Generate experimental contact/epitope labels with the proposals' 4 Angstrom definition.
- [x] Export independently loadable graph, mapping, label, CDR and embedding components.

Publication readiness is determined by the independent scientific audit, complete-file
inventories, remote checks, and the final `release.json` marker. A build directory or this
implementation checklist alone is not a ready release.

The user has now authorized a full coordinates-only PDB-REDO mirror for pretraining.
See `docs/research/preprocessing/proposal.md` for proposed downstream processing and
AlphaFold experiments. PDB-REDO indexing, decontamination, and graph export are implemented;
measured completion and exclusions belong to the release reports. AlphaFold inference is
not part of the current data deliverable.
