# Source licenses and attribution

- SAbDab2 machine-learning release v0.2.0: CC BY 4.0.
  Source: https://zenodo.org/records/22019991
  Preserve release DOI, authors, source PDB identifiers, and a description of modifications.
- PDB-REDO: source data are freely available for commercial and non-commercial use under
  https://pdb-redo.eu/license. Attribute PDB-REDO and the original structural authors;
  parent PDB policies apply where applicable.
- ESM2 baseline embeddings: generated with `facebook/esm2_t33_650M_UR50D`, distributed
  by Meta under the MIT license. Model card: https://huggingface.co/facebook/esm2_t33_650M_UR50D
  Source software: https://github.com/facebookresearch/esm
  Cite Lin et al., “Evolutionary-scale prediction of atomic-level protein structure with
  a language model,” Science (2023), https://doi.org/10.1126/science.ade2574.
  The pinned revision and inference configuration accompany the feature component; model
  weights are not included. This does not change licenses on the source sequences.
- Chemical templates: selected wwPDB/RCSB Chemical Component Dictionary records;
  source https://files.rcsb.org/ligands/download/ and https://www.wwpdb.org/data/ccd.
  Retain the pinned component names and hashes in source provenance.
- Future predictions, repairs and optional features must record their software/model/data
  terms when generated. No blanket license is assigned to absent future artifacts.

Public and private copies both require source attribution and compliance with source terms.
Preserve source PDB identifiers/coordinate hashes and source author citations when citing
individual structures. The component-specific terms above take precedence over any
automatic host license label; this dataset has no single blanket license.
