# Implemented array and index schema (v1)

All coordinates and distances use Å; SASA uses Å². Array indices are zero-based.
Numerical payloads are NPZ (`allow_pickle=False`); metadata are UTF-8 JSON, optionally
losslessly gzip-compressed as `.json.gz` TAR members. The reader verifies compressed
member SHA-256 before decompression. TARs are uncompressed containers with regular-file
members. Each reference records `shard`,
`member`, and payload `sha256`; shard inventories record file `path`, `size_bytes`,
and whole-file `sha256`. No Python objects or pickled data are required.

## Indices and independent components

`manifests/examples.jsonl` (also Parquet) has one complete supervised example per
`example_id`, frozen `split`, `parent_id`, `group_id`, source PDB, source SHA-256,
quality flags/counts and `artifacts`. The required references are `antibody`, `antigen`,
`antibody_metadata`, `antigen_metadata`, and `labels`. Optional `cdr`/`cdr_metadata`
references are present only when their annotation stage completed.
Logical IDs and author chain IDs are case-sensitive. Storage directories/TAR member
prefixes can be hashes to support ExFAT and default macOS filesystems; reference paths
are authoritative. Never infer a path from a lowercased ID or join IDs case-insensitively.

`manifests/pdb_redo.jsonl` (also Parquet) contains both complete and excluded eligible
chains. Filter `status == "complete"` before training. Complete rows have stable case-sensitive
`chain_id`, source PDB/author chain, source cluster/split, sequence hash and `artifacts.graph`
and `artifacts.metadata`. `source_kind: observed` means no additional repair was applied by
this pipeline; PDB-REDO itself is a re-refined/rebuilt experimental-coordinate source.

`shared/embeddings/index.jsonl` (also Parquet) has unique full-sequence SHA-256
`sequence_id`, `length`, `model`, `dimension`, and `artifact`. `sequences.jsonl` stores
the sequence catalog; `sequence_links.jsonl` maps accepted graphs' `example_id`, role,
canonical label chain, author-chain aliases and sequence hash. The catalog can retain
previously computed baseline sequences without a current accepted-example link: the graph
index determines usable labeled examples. Prefer canonical metadata's
per-label-chain `sequence_hashes` for graph joins. Multiple chains may share one feature file.

## Atomic graph NPZ

Let N be observed heavy atoms, R resolved residues, E directed edges, and B polymer breaks.

| Key | Dtype/shape | Meaning |
| --- | --- | --- |
| `positions` | float32 [N,3] | Centered input positions; supervised partners independently rotated |
| `atomic_numbers` | int16 [N] | Element atomic number |
| `atom_names` | Unicode [N] | Source/template atom name |
| `atom_to_residue` | int32 [N] | Index into metadata `residues` |
| `formal_charge` | int8 [N] | CCD template formal charge, not pH-dependent protonation |
| `aromatic` | bool [N] | CCD atom aromatic annotation |
| `experimental_b_factor` | float32 [N] | Source B factor; not pLDDT |
| `occupancy` | float32 [N] | Source selected-altloc occupancy |
| `polymer_break_pairs` | int32 [2,B] | Atom-index C→N pairs for otherwise sequential resolved residues whose bond distance failed the polymer cutoff |
| `ambiguous_disulfide_candidate_pairs` | int32 [2,K] | Optional unordered SG atom pairs in unresolved crowded distance-only candidate components; not covalent bonds |
| `suppressed_disulfide_candidate_pairs` | int32 [2,K] | Optional nearby SG atom pairs whose inference was blocked by explicit covalent connectivity |
| `edge_index` | int32 [2,E] | Source and target atom indices; both directions stored |
| `edge_type` | int8 [E] | 0 covalent; 1 same-partner nonbonded spatial |
| `edge_origin` | int8 [E] | 0 template; 1 polymer; 2 explicit link; 3 inferred disulfide; 4 spatial |
| `bond_order` | float32 [E] | 1/2/3/1.5 for covalent single/double/triple/aromatic; 0 for spatial |
| `edge_distance` | float32 [E] | Distance in Å in the exported frame |
| `heavy_complete` | bool [R] | All supported template heavy atoms observed |
| `backbone_complete` | bool [R] | N, CA, C, O observed |
| `truncated_directed_neighbors` | int64 scalar | Directed nonbonded selections dropped before symmetrization |
| `atom_sasa` | float32 [N] | SAbDab2 only: isolated partner SASA |
| `residue_sasa` | float32 [R] | SAbDab2 only: summed atom SASA |
| `surface_mask` | bool [R] | SAbDab2 only: residue SASA > 0; not a point cloud |

Spatial neighbors use a 5 Å radius and nearest 32 nonbonded selections per atom, followed
by symmetric union. This is **not a strict maximum degree of 32**. Covalent edges are
additional. Antibody heavy/light chains share the antibody graph; all selected protein-antigen
chains share the antigen graph. No antibody–antigen contact edge is a graph input.
Only selected supported protein-polymer atoms are included: hydrogens/deuterium,
solvent, nonpolymer ligands and attached nonpolymer glycans are not graph nodes.
SASA fields are absent in the pretraining source; absence is not a measured zero.
Choose common input features across sources or use an explicit optional-feature mask.

Graph policy 2 prioritizes accepted source covalent connectivity. A cysteine SG with
conflicting multiple explicit inter-residue covalent partners is quarantined. For otherwise
free CYS SG atoms within 2.3 Å, infer a disulfide only when the connected candidate component
has exactly two atoms. Larger components remain ambiguous: candidate atom pairs are retained
without assigning covalent bonds. Pairs blocked by explicit connectivity are retained in
the suppressed array. The ordinary spatial-neighbor policy remains in force; these candidate
annotations are uncertainty provenance, not confirmed disulfide bonds or labels.
Both pair arrays use atom offsets when batching, and default to empty int32 [2,0] in the
reader for audited unchanged legacy payloads. Such payloads may omit the raw optional keys.
The per-example/chain record identifies `graph_policy_version: 2`. Pretraining quality flags
include `ambiguous_disulfide_candidates_not_assigned` and
`disulfide_candidates_suppressed_by_explicit_connectivity`; supervised records expose
partner-specific counts/flags. See the disulfide audit and adoption reports for exact scope.

## Residues, full sequence, and missingness

Metadata `residues` is ordered exactly like residue-indexed arrays. Fields include label
`chain_id`, `author_chain_id`, source `label_seq_id`, zero-based `sequence_index`, author
`auth_seq_id`, insertion code, residue name/one-letter code, selected altloc, and completeness.
`chains[label_chain_id]` gives the expected full `sequence`, source entity ID and author ID.
Its `sequence_to_residue` inverse mapping has one entry per full-sequence position, -1
for unresolved positions; `sequence_id` is the full-sequence SHA-256.
Supervised `sequence_hashes[label_chain_id]` gives the full-sequence hash.
Canonical label-chain IDs are the graph-join keys. Where source annotations alias
identical chains, `author_chain_ids`/sequence-link alias fields preserve that ambiguity;
do not invent a unique annotated-chain correspondence or CDR assignment.

There is no atom/residue graph row for a wholly unresolved sequence position. Construct its
mask on the full sequence by scattering resolved rows at `sequence_index`; leave all other
positions masked. Missing/incomplete residues must not become known negatives. Do not equate
author residue numbering or graph row index with full-sequence position. Compare sequence
strings/hashes when joining optional features, then gather the residue embeddings.

`input_rotation` in supervised metadata is provenance, not an input feature. The default
reader removes it. Original relative partner placement is intentionally absent from model
inputs. The original centroid is not exported; generate optional surfaces in the exported
frame, rather than assuming an independently generated raw-CIF surface is aligned.

## Labels NPZ (SAbDab2)

Labels are derived from observed antibody/antigen heavy atoms at distance ≤4 Å in their
source complex, before independent partner transforms. Let Ra/Rg denote resolved antibody/
antigen residues and K the positive observed residue pairs.

| Key | Dtype/shape | Meaning |
| --- | --- | --- |
| `contact_pairs` | int32 [2,K] | Row 0 antibody residue index; row 1 antigen residue index |
| `epitope_labels` | bool [Rg] | Antigen residue has any observed positive pair |
| `strict_label_mask` | bool [Rg] | Observed positives, plus negatives only when antigen and antibody completeness permits |
| `observed_residue_mask` | bool [Rg] | True for the represented observed antigen residues |
| `antigen_heavy_complete` | bool [Rg] | Antigen completeness relevant to negative-label interpretation |
| `antibody_heavy_complete` | bool scalar | All represented antibody residues complete and no internal expected-sequence gap |
| `antibody_internal_sequence_complete` | bool scalar | No unresolved internal antibody sequence positions |
| `strict_mask_has_negatives` | bool scalar | At least one strict-mask negative is available |

Observed contacts are reliable positives; missing atoms/residues can hide contacts.
`observed_residue_mask` is not a claim of complete negative labels. `strict_label_mask`
can be positive-only for an example. Report mask choice and support counts for metrics;
do not report negative-class performance from positive-only data. A dense contact matrix
is not stored: build it from `contact_pairs` only after selecting an explicit missingness policy.
Retain zero-contact examples in pooled residue metrics. For per-example AP/MCC and other
undefined/one-class cases, declare a convention and report metric coverage; do not silently
drop them. A zero observed-contact example is not proof that the partners cannot bind.
The antibody completeness rule checks internal expected-sequence gaps, not complete
terminal coverage. Even the strict mask is an operational uncertainty policy, not proof
that missing terminal residues cannot hide contacts. Use `sequence_to_residue` to require
full expected-sequence coverage as an additional, explicitly named policy when needed.

## Optional CDR NPZ

`cdr_region` int8 [Ra]: -1 unknown, 0 framework, 1/2/3 HCDR1/2/3, 4/5/6 LCDR1/2/3.
`cdr_mapping_known` bool [Ra] separates unknown mapping from framework; `cdr_mask` bool [Ra]
selects known CDR residues. Source IMGT numbering is mapped only when the source antibody
sequence has an unambiguous exact correspondence to expected sequence. IMGT ranges are
27–38, 56–65 and 105–117 (including numbered insertions within the ranges); see associated
JSON mapping status. Do not treat unknown as framework or manufacture negative CDR labels.

## Optional ESM2 NPZ

`embedding` float32 [L,1280], `sequence` scalar Unicode, `sequence_id` scalar Unicode hash,
and `window_weight` float32 [L] (all > 0). The model is frozen ESM2 t33 650M; pinned model
revision, hidden layer, dtype and long-sequence window/overlap policy are in `model.json`.
No model weights are redistributed. These are full-sequence features including positions
without observed coordinates; gathering them does not make unresolved positions supervised.

```python
# embedding_index is keyed by sequence_id from shared/embeddings/index.jsonl.
# metadata is the canonical antibody or antigen mapping loaded from that example.
residue = metadata["residues"][residue_index]
chain = metadata["chains"][residue["chain_id"]]
cached = reader.read_artifact(embedding_index[chain["sequence_id"]]["artifact"])
assert cached["sequence"].item() == chain["sequence"]
residue_feature = cached["embedding"][residue["sequence_index"]]
```

## Batching and integrity

Offset atom indices in `edge_index` and `polymer_break_pairs` by each graph's atom count,
and `atom_to_residue` by its residue count. Contact-pair row 0 uses the
antibody residue offset and row 1 the antigen offset. Keep separate partner batch vectors.
For per-chain embeddings, gather using the residue's chain and full-sequence index first.
Do not concatenate metadata or feature arrays from independent files by row order.

`manifests/export-files.json` describes immutable data/documentation/provenance files;
it intentionally excludes itself and `release.json`. The latter is a final publication
control marker. `reports/publication-verification.json` is added with the ready marker.
The ready marker pins the verified data commit and export inventory SHA-256; pin a release
tag/commit in all training runs. A whole-file hash validates unchanged bytes, not scientific
correctness: inspect the separate processing, split, graph and label reports.

## Training-only local structural augmentation

`manifests/augmentations.jsonl` accounts for both accepted (`status: complete`) and
excluded attempted views. `augmentations.parquet` contains accepted views only. Four
explicit failures are retained in this release's JSONL; canonical observations are not
removed when augmentation fails. Source JSONL is authoritative for optional metadata.
The repaired augmented Parquet includes the union of original keys and
`source_record_json`, a lossless serialized original record preserving missing versus
explicit null versus empty list. Its fidelity report records old/new SHA-256 and the
postprocessing implementation hash. No generator, source JSONL or physical audit changed.

Each accepted row identifies its `parent_id`, `embedding_parent_id`, `variant_role`,
`augmentation_method: sidechain-chi1-v1`, `seed_hex`, attempts, changed-residue/atom counts,
and artifact references. All rows have split `train`. A changed partner's graph and mapping,
plus `augmentation_provenance`, live in `sabdab2/augmentations/sidechain-chi1-v1/` shards.
Labels, CDR and the unchanged partner reference exact canonical payloads. Sequence features
are inherited by parent/full-sequence hash rather than recomputed or duplicated.
`ReleaseReader.load_example(record)` works unchanged; inspect augmentation provenance
separately with `read_artifact`, and keep diagnostic/QC provenance out of encoder features.

The method makes bounded native-centered chi1 perturbations of complete observed residues,
with protected covalent/ring/metal context. Native backbone coordinates, atom identity,
sequence mappings and experimental uncertainty annotations are preserved. Exported variants
are centered independently and use the parent's independent rotation, so compare backbone
positions after accounting for the input-frame translation. Spatial edges/distances and
isolated-partner SASA are recomputed. No native relative partner centers are published.

Independent geometry replay/contact/clash/graph checks cover all 9,314 accepted views;
SASA was independently recomputed for 64 sampled views. The heavy-atom overlap proxy accepts
no new/worsened clash beyond the declared 0.02 Å tolerance in the available coherent
first-model source environment. The full observed 4 Å residue-contact matrix is identical.
This is not MolProbity certification, an energy ranking, MD, AlphaFold prediction,
a thermodynamic ensemble or an achieved model-performance result.

Evaluate on canonical validation/test only. Parent-aware training weights/sampling avoid
letting parents with more accepted views dominate. Never randomly resplit variant rows.
The strict/observed-label mask limitations remain unchanged; augmentation creates no new
experimental measurements or confidence. Future geometry-dependent surfaces must be
regenerated/aligned for the changed partner; parent sequence embeddings remain reusable.

## Coordinate provenance and metadata normalization

PDB-REDO rows additionally preserve `source_coordinate_sha256`, `coordinate_snapshot`,
and `actual_source_sequence_ids`. Accepted rows require the parsed sequence hash list to
be exactly the singleton frozen `sequence_id`; failures may have null/unavailable fields
in the fixed Parquet schema. Metadata records `frozen_sequence_id` and
`sequence_identity_verified: true`. Current coordinate acquisition is Nov 6, 2026;
historical membership/decontamination inputs were frozen against the prior mirror.

Audit pins are exact for indices and numerical payloads. Human-facing metadata may have
machine paths replaced by `${PROJECT_DATA_ROOT}`/`${PROJECT_REPOSITORY}` in a public export.
`provenance/export.json` records original/exported metadata hashes; these declared path-only
transformations remain traceable without altering source data or science results.

### Canonical index representation erratum

The initial `v0.1.0-supervised` numerical data and JSONL remain valid and immutable. Its
canonical Parquet inference omitted rare `case_collision_source_verified` and `quality_flags`
columns. New releases repair only this metadata representation, adding the union of keys and
lossless `source_record_json`; all 6,150 records, including nested objects, are independently
round-tripped to authoritative JSONL. Graphs, labels, splits, source JSONL and scientific
fingerprints are unchanged. See `reports/sabdab2-parquet-fidelity.json` for old/new SHA-256.
The analogous augmentation repair is recorded separately. To recover exact optional-field
presence from a repaired Parquet row, use `json.loads(row["source_record_json"])`.


## Shared-deposition validation limitation

The frozen sequence-group split is not completely PDB-deposition-disjoint. Exactly two
source entries, [6ITC](https://www.rcsb.org/structure/6ITC) and
[8YA0](https://www.rcsb.org/structure/8YA0), contribute distinct entity pairs across
train/validation: antibody C → antigen A in training group 2 and antibody V → antigen E
in validation group 1092. Actual full-chain sequence hashes and declared groups have no
cross-split overlap; the official test set has no source PDB-ID overlap with either.
This does not establish independence of every deposition context or remote structural family.

Preserve the published primary split. As an explicitly secondary PDB-disjoint validation
sensitivity analysis, exclude `pdb_00006itc_V_+` and `pdb_00008ya0_V_+` from evaluation,
leaving 516 validation examples; do not silently replace the 518-example primary result.
This disclosure does not modify canonical JSONL indices, numerical payloads or training-augmentation lineage.
The final crosscomponent split/lineage report records the exact IDs and independent checks.
