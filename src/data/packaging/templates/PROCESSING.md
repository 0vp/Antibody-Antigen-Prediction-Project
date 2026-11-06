# Implemented processing and reproduction

The exact code and dependency lock snapshot accompanying this export is authoritative.
`provenance/export.json` records its Git HEAD and whether the working tree differed;
individual snapshot files are hashed in `manifests/export-files.json`. Source identities,
coordinate hashes, source split groups and exclusions remain in the component indices.
This document describes implemented processing, not achieved model performance.

## Observed supervised complexes

1. Pin SAbDab2 v0.2.0 `abag_split.csv` and source instance mmCIFs. Select examples with
   protein antigens using paired antigen-chain/type annotations; resolve actual chain
   roles against structural entities and reject ambiguous/unsupported cases.
   Verify all 15,810 source CIF members against the archive. Its 51 casefold filename
   collision groups (102 logical IDs) require hashed recovery paths on ExFAT/default macOS;
   use `source_file(raw, instance)` rather than constructing a raw filename. Keep logical
   IDs case-sensitive while using hashed processed storage keys and TAR member prefixes.
2. Preserve official antibody–antigen test membership. Allocate approximately 10% of
   official training to validation as whole `ab_ag_cluster` groups with seed 230224;
   subset-sum allocation balances example count and XRAY/EM composition. Frozen source
   candidate IDs and measured allocation are in `sabdab2/splits/`. Exclusions retain
   their original parent split; count only complete exported records for model use.
3. Parse the first structural model and deterministic residue-coherent alternate location.
   Keep resolved supported heavy atoms, author/label chain and residue identities, sequence
   correspondence and completeness. The CCD templates cover 20 standard amino acids plus
   SEC, PYL and MSE. Unsupported chemistry is rejected rather than silently invented.
4. Compute observed ≤4 Å heavy-atom residue contacts in the original complex. Preserve
   positive contacts, epitope labels and completeness-dependent negative-label masks.
5. Build separate antibody/antigen atomic graphs with CCD/geometry-checked polymer bonds,
   accepted within-partner explicit covalent/disulfide links and conservative disulfide
   inference. Graph policy 2 gives explicit inter-residue connectivity priority, quarantines
   conflicting explicit SG partners, and infers distance-only SG disulfides solely in
   isolated two-atom candidate components. Larger candidate components and explicitly
   blocked pairs remain separately recorded uncertainty arrays, not covalent bonds.
   Record ignored links and polymer breaks. Add same-partner 5 Å spatial edges using
   nearest-32 directed selections followed by symmetric union. Preserve all retained
   heavy atoms, including interior context. No observed intermolecular edge is an input.
6. Compute isolated-partner FreeSASA annotations. Center partners independently and apply
   independently seeded rigid rotations, removing the native relative bound pose from
   input coordinates. Contact labels retain the source residue correspondence.
7. Map source IMGT CDR annotations only where sequence correspondence is unambiguous;
   unknown CDR mappings are explicit. Export canonical graph/mapping/label/CDR components
   to moderate TAR shards with non-pickle NPZ and SHA-256 indexed references.

## Unlabeled pretraining corpus

The authorized acquisition mirrors all current PDB-REDO final coordinate files at the
recorded snapshot date. The raw mirror is not redistributed here. The processed corpus
uses published historical RDE cluster/split membership reconciled to the current files;
it is not a claim that every current mirrored structure becomes a graph.

`pdb_redo/splits/chain-index.jsonl` records current-coordinate indexing and statuses.
Screen whole historical clusters touched by held-out supervised PDBs or sequence homologs
before graph generation, and resolve current-sequence conflicts between pretraining splits.
`decontamination.json` records the exact MMseqs2 command thresholds, orientation/coverage
modes, counts and limits. Sequence screening does not prove absence of remote structural
homology. `eligible-chains.jsonl` freezes selected inputs; `excluded-chains.jsonl` records
selection reasons. Reject remaining unsupported/malformed chains explicitly during graph
generation. Unlabeled single-chain graphs use the same chemistry and spatial-edge policy,
centered coordinates, and no contact/epitope labels or SASA annotations.

## Frozen sequence features

When the embedding component is present, the ESM2 t33 650M model is pinned by revision.
Run frozen inference on unique full sequences for both partners. Long sequences use
overlapping windows and weighted averaging; exact lengths/stride/weighting and dtype are
in `shared/embeddings/esm2-650m/model.json`. Validate sequence hashes, exact feature shape,
finite values and complete positional coverage before exporting features. Shared sequence
features do not change supervised split assignments. The optional proposed AbCDR-ESM2
paired-antibody encoder is not part of this baseline or release.

## Reproduction and publication commands

Set `PROJECT_DATA_ROOT` to an existing storage directory. The local project requires
`/Volumes/T9` to be mounted before writing under it; another teammate can choose a different
existing data root. Raw sources and chemistry templates are required for reprocessing.

```sh
uv sync --locked
uv run python -m data.preprocessing.sabdab2.pipeline --release-id v0.1.0-draft
uv run python -m data.preprocessing.annotations.export_cdr --release-id v0.1.0-draft
uv run python -m data.packaging.shards --release-id v0.1.0-draft
uv run python -m data.preprocessing.pdb_redo.index --release-id v0.1.0-draft
uv run python -m data.preprocessing.pdb_redo.screen --release-id v0.1.0-draft
uv run python -m data.preprocessing.pdb_redo.graphs --release-id v0.1.0-draft
uv run python -m data.packaging.pdb_redo_index --release-id v0.1.0-draft --write
# The finalized ESM archive and its SHA-256 sidecar must exist before this stage.
uv run python -m data.packaging.embeddings --release-id v0.1.0-draft
uv run python -m data.packaging.export --release-id v0.1.0-draft
# Review preflight, include explicit final reports/source provenance, then materialize.
uv run python -m data.packaging.export --release-id v0.1.0-draft --write
uv run --with huggingface_hub python -m data.packaging.publish --release-id v0.1.0-draft
# --publish uploads the verified allowlist and publishes readiness only after remote checks.
```

Detailed acquisition, sequence extraction/GPU inference and measured release quality are
in the source snapshot and accompanying provenance/reports. Commands above name stage
entry points; use `--help` for required source/checkpoint arguments. The raw mirror,
individual intermediate examples, scratch MMseqs databases/alignments, transfer TARs,
credentials and model weights are not public export components.

## Implemented training-only chi1 variants

The optional `augmentation` component is generated from accepted canonical training parents
only. It targets one antibody and one antigen view per parent, bounded to 24 attempts;
failed views remain explicit rather than relaxing acceptance criteria. Production produced
9,314 accepted views from 4,658 of 4,659 parents, with four exclusions. No canonical parent,
validation or test example is removed or augmented in place.

The generator samples small native-centered chi1 changes at complete observed residues,
preferring known antibody CDR or exposed antigen sites when available. Crosslinks, rings
and metal/covalent context are protected. It retains atom identity/native backbone and
accepts only views preserving the full observed 4 Å residue-contact matrix and the declared
heavy-atom clash proxy (0.02 Å worsening tolerance), including the available source environment.
The changed graph, spatial relations and SASA are refreshed; inherited experimental B factors
and occupancy remain parent annotations rather than synthetic-coordinate confidence.

Independent scientific replay covers every accepted view; independent SASA recomputation is
sampled (64 views). A separate integrity audit checks every new payload, canonical reference
reuse, training-only lineage and Parquet fidelity. Both reports must pass and bind the exact
production index/run/configuration before export or upload. `*-smoke` paths are excluded.
The generation report remains immutable; publication approval is represented only by the
later ready marker. These are conservative robustness views, not MD/AF ensembles or a
claim of SOTA model performance. See generation/run/scientific/packaging/fidelity reports
for exact settings, exclusions, scope denominators, hashes and limitations.

## Cloud acquisition and leakage-screen provenance

Bulk processing runs on the VM. Canonical PDB-REDO membership, CPU reference screening and
split/sequence criteria remain frozen; an additional GPU held-out search removes whole
clusters monotonically. The retained CPU internal train/validation/test exclusions were
not replaced by an unperformed internal GPU run. The public compact CPU reference TSVs,
freeze/audit/decontamination JSONs and GPU supervised TSV/provenance files preserve the
actual evidence without duplicate baseline eligible/excluded corpora or scratch databases.

The VM acquired exactly 130,008 selected current CIFs on Nov 6, 2026, separately from the
older full local mirror. Before construction each parsed chain must match its frozen full
sequence hash; changes are excluded rather than silently changing the screened cohort.
Per-record raw-coordinate hashes, acquisition/run provenance and an exact-source archive
retain the actual bytes because the upstream databank is mutable. This archive is preserved
outside the curated HF processed release; a date label alone is not an immutable source.

## Scope of the side-chain augmentation literature

Side-chain conformations are naturally described through torsions; backbone-dependent
rotamer distributions characterize preferred angles and their variability
([Shapovalov and Dunbrack, Structure 2011](https://doi.org/10.1016/j.str.2011.03.019)).
The implemented bounded perturbation around the observed χ1 is a project-specific
robustness augmentation. It does not sample that published rotamer library or estimate
its probabilities, and its native-centered acceptance distribution is not a calibrated
physical ensemble.

Steric contacts are a useful structural quality check, but comprehensive all-atom
validation also uses hydrogen-aware contacts, torsion and other geometry criteria
([Chen et al., MolProbity 2010](https://doi.org/10.1107/S0907444909042073)).
Our explicitly documented heavy-atom overlap proxy and label-preservation audit do not
constitute a MolProbity clashscore or comprehensive experimental structure validation.
These references motivate the representation and the limits of the proxy; they do not
establish improved downstream model performance for this augmentation.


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

The final PDB-REDO manifest accounts for 315,336 eligible candidates: 294,801 accepted
chains and 20,535 explicit quarantines. The supplemental exclusion review distinguishes
unsupported components/microheterogeneity, geometry/connectivity/mapping conflicts and
pipeline coverage limitations. In particular, five source entity/`entity_poly` coverage
cases and six missing numeric B-factor cases are parser/input-coverage exclusions;
they are not declarations that those coordinate files are intrinsically invalid.
One live-source sequence change was caught by the frozen-sequence identity guard.
No resource-exhaustion exceptions were counted as scientific exclusions. The exact
source bytes and full reasons remain available for future policy improvements.
