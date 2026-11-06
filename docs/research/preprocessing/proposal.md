# Preprocessing proposal for antibody specific epitope prediction

Prepared November 5, 2026. Scope: the November 10 [A] milestone, followed by a controlled study of structural robustness. This is a research plan; downstream preprocessing and the proposed experiments are not implemented yet.

Build one versioned structural dataset that feeds both the WALLE-based CS230 model and the SurfBind atomic–surface extension for CS224W. The scientific question is whether atomic representations and structural pretraining improve antibody-specific epitope prediction, particularly when experimental input structures are replaced by predicted or alternative conformations. Data quality, leakage control, and matched evaluation come before adding conformations. This is informed by current literature, not a claim that the proposed method has achieved state-of-the-art results.

## What the reports commit us to

The [CS230 proposal](../../../report/cs230/proposal/main.tex) describes separate antibody and antigen atomic graphs, PDB-REDO pretraining, residue pooling, PLM fusion, and joint contact/epitope supervision on a WALLE-based model. The [CS224W proposal](../../../report/cs224w/proposal/main.tex) adds atoms to SurfBind through antigen surface fusion and antibody structural tokens; contact supervision and antibody PLM replacement are separate experiments. The shared preprocessing should support both without deciding the model architecture for teammates.

The existing graph schema is a draft. Before implementing the full pipeline, extend it with full-sequence mappings, validity masks, chemistry features, and explicit provenance. Preserve these fields even when a baseline adapter does not consume them.

## Two datasets with different purposes

| Dataset | Role | Acquisition and handling |
| --- | --- | --- |
| SAbDab2 v0.2.0 | Supervised antibody–antigen structures and experimental labels | Keep the pinned release and official antibody–antigen split. The verified release has 15,810 instances; 6,155 contain at least one protein antigen, with 5,181 training and 974 test instances. |
| PDB-REDO | Unlabeled structural pretraining | Mirror all current final mmCIF coordinate files, as requested. Exclude density maps and attic revisions. Freeze a chain manifest before training; a live mirror is not the historical SurfBind training dataset. |

SAbDab2 distributes its antigen-aware split and chain metadata with the release. PDB-REDO offers rebuilt, re-refined coordinates via HTTPS and rsync. Preserve raw files and record retrieval dates and licenses. [SAbDab2 release](https://zenodo.org/records/22019991), [PDB-REDO download documentation](https://pdb-redo.eu/download), [usage policy](https://pdb-redo.eu/license).

The published RDE cluster file contains 38,413 cluster headers; its split lists contain 36,492 training, 193 validation, and 1,728 test clusters. Those metadata files are downloaded. SurfBind reports 50% identity clustering of PDB-REDO chains and cluster-balanced sampling; use the published lists as a reproducibility reference, then check which chains remain available in the current mirror. Do not assume that downloading today's databank reproduces those historical memberships. [RDE data and scripts](https://github.com/luost26/RDE-PPI/tree/main/data), [SurfBind](https://doi.org/10.1145/3770855.3818825).

Local metadata inspection reveals two important constraints: protein-containing examples include 3,450 X-ray and 2,705 EM structures; 1,509 also contain other antigen types. Keep an explicit protein-chain selection policy rather than silently treating every annotated antigen as protein. The official training set has 368 antibody–antigen groups; the two largest contain 1,551 and 1,035 examples. Counts after filtering will differ and must be reported.

## What recent work changes about the plan

SurfBind's published benchmark uses an older SAbDab collection and a different split. Its 4 Å contact rule, surface modeling, and structural robustness analysis are useful references, but its reported scores cannot be treated as results on our SAbDab2 test set. [SurfBind](https://doi.org/10.1145/3770855.3818825).

AsEP/WALLE instead uses a 4.5 Å heavy-atom contact rule, antibody CDR graphs, antigen surface residues, and explicit sequence-to-structure mapping. Keep a native reproduction track separate from a WALLE adaptation trained on our 4 Å labels. [AsEP methods and appendix](https://arxiv.org/html/2407.18184).

AtomSurf provides a practical example of separate graph, surface, and sequence artifacts with local feature exchange. GearBind provides atom/residue geometric modeling ideas, but predicts affinity changes and uses complex interfaces. We can borrow representation choices; using known antibody–antigen interface edges would reveal the answer in our epitope-localization task. [AtomSurf](https://arxiv.org/html/2309.16519), [GearBind](https://www.nature.com/articles/s41467-024-51563-8).

PEPNet is a 2026 point-cloud comparator on AsEP. The August 2026 LF3DRoPE preprint reports strong MCC on AsEP splits using local-frame geometry and explicitly examines invariance. Neither establishes a ranking against SurfBind on SAbDab2. Their practical lesson is to preserve backbone atoms, CDR annotations, and a consistent surface-residue mask, and to check independent partner rotations. [PEPNet code](https://github.com/Zhijian-Xu/PEPNet), [LF3DRoPE](https://arxiv.org/html/2608.01092v1).

## Proposed preprocessing pipeline

```mermaid
flowchart TD
  S[SAbDab2 experimental complexes] --> M[Chain and sequence mapping]
  M --> Q[Deterministic cleanup and quality masks]
  Q --> L[Experimental contact labels]
  Q --> I[Separate partner inputs]
  I --> G[Atomic graphs and optional surface features]
  L --> X[Versioned examples and split manifests]
  G --> X
  R[PDB-REDO coordinates] --> C[Chain deduplication and held-out overlap exclusion]
  C --> P[Unlabeled graphs for pretraining]
  A[AlphaFold predictions or alternative structures] --> V[Sequence mapping and structure quality checks]
  V --> G
```

### Preserve the official split before generating artifacts

Select instances containing `PROTEIN` in the slash-delimited antigen types. Pair each chain with its corresponding type; retain protein antigen chains and the annotated antibody variable chains. Log excluded peptide, nucleic-acid, sugar, ion, and hapten chains. Retain annotations about excluded cofactors/glycans because they may affect biological accessibility. Flag mixed-type examples for a sensitivity analysis instead of discarding all 1,509 automatically.

Use `INSTANCE` as the stable example ID and `ab_ag_split` as the source train/test assignment. Keep all 974 official protein-containing test instances in the audit manifest, including any later exclusion reasons. Select validation examples only from official training, keeping whole `ab_ag_cluster` groups together. Target about 10% of training examples, not exactly 520 at the expense of grouping. Choose a deterministic group allocation that balances method, antibody type, lengths, and cluster sizes; publish the actual composition and residual imbalance. Never split giant groups merely to hit a target size.

Assign all copies, crops, conformations, predictions, and decoys of an example to its parent's split. Audit duplicate sequences and identical structures across splits. Use cluster-balanced sampling for training if needed; preserve natural example frequencies at evaluation and report group-level metrics as well.

### Parse structures without losing biological identity

Use mmCIF throughout. Preserve `label_asym_id`, `auth_asym_id`, entity ID, `label_seq_id`, author residue number, and insertion code. Resolve chain roles from release annotations and check the author-to-label chain mapping against actual atom records. Validate the curated complex's chain membership; do not generate crystal neighbors as additional antigens or blindly regenerate an assembly around an already curated complex. The mmCIF dictionary distinguishes polymer entities, coordinate records, and biological assemblies. [wwPDB guide](https://mmcif.wwpdb.org/docs/user-guide/guide.html).

Use the first structural model for the milestone. Select a coherent residue alternate conformation by summed occupancy, with deterministic ties and shared blank-altloc atoms; avoid creating an artificial side chain by choosing each atom independently. Exclude zero-occupancy atoms. Preserve the original records and write every choice to a processing log.

Represent resolved heavy atoms only. Exclude solvent and non-protein chains from the initial graph policy, retain disulfides and valid cross-residue covalent links, and flag modified/unknown residues for explicit handling. Do not silently turn unknown chemistry into a standard residue. Keep observed coordinates unchanged in the primary track. Repaired side chains, protonated structures, and relaxed structures are distinct derived versions.

### Make sequence alignment a first class artifact

Retain expected sequences from the release and mmCIF polymer annotations, plus observed sequences and atom/residue tables. The expected sequence may include regions beyond the cropped variable-domain coordinates. Never equate a cropped structure's residue row with its position in a full-chain PLM embedding.

Join resolved atoms to polymer positions using mmCIF identifiers where reliable, then verify residue identities and sequence agreement. Fall back to an explicit sequence alignment with an ambiguity flag; quarantine ambiguous mappings rather than shifting indices until shapes match. Preserve chain boundaries and insertion codes. Output full-sequence-to-resolved-residue and inverse mappings, plus resolved, backbone-complete, side-chain-complete, and scoring-valid masks.

Unresolved positions have no structural supervision; they are not negative epitope labels. A predicted replacement can supply coordinates at those positions, but does not create experimental labels for them. Score matched structure comparisons on the same eligible residue intersection and report coverage loss.

### Generate labels before separating the partners

Define residue contact by the minimum observed heavy-atom distance between the experimental antibody and antigen. Use `distance <= 4.0 Å` as our explicit v1 implementation convention and document the boundary choice. Antigen epitope labels are the OR over antibody residue contacts. Store sparse positive contact pairs and residue validity masks; all other eligible pairs are negatives, not missing values.

Missing atoms make observed negative contacts less certain. Keep positive observed contacts, flag incomplete residues and antibody quality, and exclude uncertain negatives from the primary scoring mask according to a documented completeness policy. Report a broader observed-atoms-only sensitivity analysis separately. Do not fabricate missing atoms to improve completeness statistics or regenerate ground truth from an AlphaFold prediction.

Keep an optional 4.5 Å label export for native AsEP comparisons. A geometric edge radius is a separate parameter from a labeling threshold. Evaluate every adapted model on exactly the same v1 labels and residue mask. [AsEP](https://arxiv.org/html/2407.18184).

### Separate graph context from evaluation candidates

Build one antibody partner graph, preserving H/L chain boundaries, and one antigen partner graph, preserving multiple protein antigen chains. Keep interior atoms as context. Compute solvent accessibility on the isolated antigen partner, including retained antigen oligomer chains but excluding the antibody. Compute any surface features under that same input policy. Otherwise the bound antibody can hide precisely the surface we need to predict.

Use an isolated-partner surface mask for primary residue scoring; report all-resolved-residue scoring separately. Predeclare the accessibility algorithm, radii, probe radius, and residue aggregation convention. For the milestone, a standard 1.4 Å probe and ASA > 0 candidate mask are proposed starting choices, not tuned results. Check and report any known positives excluded by this policy. Surface-only results should not be pooled with all-residue results under one metric label.

Never crop antigens around the experimentally observed epitope. If graph-size limits require cropping, use inference-available surface tiling with documented coverage and aggregate tile predictions. Center partners separately and use independent rigid transforms as a direct diagnostic, so a decoder cannot exploit their original bound placement. Preserve experimental complex coordinates only in label-generation artifacts.

### Construct chemical and spatial edges separately

Start with element, known formal charge, aromaticity, residue identity, atom role, and backbone/CDR masks, each with explicit unknown values where needed. Atom names and residue IDs remain mapping metadata and should be controlled when masking chemistry during pretraining. Do not reuse experimental B-factors as AlphaFold confidence features.

Build covalent edges from residue chemical templates, polymer connectivity, and explicit links, followed by geometric sanity checks. Spatial closeness alone does not establish a bond. The wwPDB Chemical Component Dictionary provides chemical definitions and bond information; pin the definitions used. [CCD](https://www.wwpdb.org/data/ccd).

Add a separate directed nonbonded neighbor relation within a proposed 5 Å radius, capped at 32 neighbors per atom to control memory. Tune the cutoff/cap on validation only and measure the effects of truncation. Store distances or recompute them from coordinates; RBF expansion can remain in the encoder. Never add observed antibody–antigen edges to the input. Optional surfaces and nearest-atom correspondence are separate artifacts for CS224W, with all correspondences restricted to the same partner.

## PDB-REDO pretraining without held-out contamination

Download all coordinates, but train only from an audited chain manifest. Cluster sequences at 50% identity for redundancy control and sample a cluster before sampling a chain. Current sequences and chain IDs must be reconciled with the historical RDE lists, with missing/renamed chains logged.

For the strict inductive experiment, exclude validation/test PDB entries and homologous held-out antigen/antibody chains from pretraining. A proposed conservative antigen screen starts at 40% identity with 80% aligned coverage, supplemented by fragment/domain overlap checks; publish thresholds, exact-match removals, and remaining overlaps. This screen is a project design choice, not a claim of guaranteed absence of all structural homology. Run it after the supervised validation split is frozen. A model pretrained on unlabeled held-out structures is a different, transductive setting and must be labeled separately.

Start with the proposals' masked chemistry objective, masking redundant identity encodings as well as the target feature. Compare atom masking with a harder residue-block mask later. Retaining connectivity and geometry provides contextual clues; use a trivial reconstruction baseline to detect an uninformative objective. Coordinate denoising or side-chain reconstruction is a separate ablation. Refine-PPI motivates learning about uncertain structures, but its reported task is mutation-effect prediction, not epitope localization. [Refine-PPI](https://arxiv.org/html/2601.06214v1).

## Where AlphaFold belongs

Three different kinds of variation must stay separate:

| Variation | Example | Appropriate treatment |
| --- | --- | --- |
| Coordinate frame | Rotate the entire antigen without changing its shape | Invariant geometric features or an equivariant encoder; no structure prediction needed |
| Internal conformation | A loop moves or a side chain adopts another rotamer | Alternative experimental structures or a carefully checked predicted ensemble; one graph per conformation |
| Relative binding pose | The antibody approaches another face of the antigen | Docking/co-folding, where AF-Multimer/AF3 generates candidate complexes |

An atomic graph represents the supplied conformation. It does not generate a trajectory or alternative pose by itself. A dynamic neighbor graph may change as coordinates change, but that also requires a model or sampler that updates coordinates.

### Recommended first AlphaFold experiment

After the November 10 handoff, choose a preregistered pilot of about 20 validation examples across lengths, antibody types, and structural completeness. Obtain exact-sequence predicted antigen structures and predicted antibody Fv structures; preserve the heavy/light pairing rather than independently folding the two chains. Compare experimental/experimental, predicted-antigen/experimental-antibody, and both-predicted inputs with the same trained epitope model.

Keep experimental labels fixed and transfer them through verified sequence correspondence. Use matched residue masks, retain failed predictions in the availability report, and report performance versus confidence and structural deviation. Sequence matching is necessary; a UniProt accession match alone is insufficient for engineered constructs. Predictions of full-length proteins and isolated fragments are different input conditions.

MsgaBpred provides precedent for predicted antigen structures and transferring experimental annotations, but is antigen-only, so it is not a replacement for our antibody-specific evaluation. [MsgaBpred](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1014195).

### A feasible extension for multiple conformations

First look for repeated experimental structures of the same sequence/pair already present in SAbDab2. Keep them grouped. Do not pool labels across different antibody partners merely because their antigens match. Then, for a small subset, generate a fixed number of predictions, cluster genuinely different internal conformations, and compare a single model with mean-prediction aggregation. Treat between-conformer disagreement as a robustness signal, not calibrated physical uncertainty.

AF-Cluster demonstrated alternative-state prediction using MSA clustering for selected proteins. That does not make repeated standard AlphaFold calls a general sampler of molecular dynamics. AlphaFold confidence is not a Boltzmann weight; repeated seeds can produce near-identical conformers or alternative docking hypotheses. [AF-Cluster](https://pubmed.ncbi.nlm.nih.gov/37956700/), [analysis of fold-switched predictions](https://www.nature.com/articles/s41467-024-51801-z).

For co-folded complexes, derive a separate AF contact baseline from predicted distances. Compare top-ranked and fixed-budget ensemble predictions against experimental labels; never choose the best seed using test ground truth. Store pLDDT, PAE, and inter-chain confidence separately. AF3 can predict complexes, but confidence and interface recovery need independent assessment. [AF3](https://www.nature.com/articles/s41586-024-07487-w?error=cookies_not_supported), [confidence documentation](https://www.ebi.ac.uk/training/online/courses/alphafold/alphafold-3-and-alphafold-server/how-to-assess-the-quality-of-alphafold-3-predictions/).

AbEpiTope and DeepRank-Ab already study scoring predicted interfaces. Simply combining AlphaFold and a graph model would not establish novelty. FoldBench also finds that broader sampling needs reliable ranking. Our narrower contribution should be a controlled test of whether pretrained atom features improve localization and robustness under matched inputs. [AbEpiTope](https://pubmed.ncbi.nlm.nih.gov/40512857/), [DeepRank-Ab](https://www.nature.com/articles/s42003-026-10408-4?error=cookies_not_supported), [FoldBench](https://www.nature.com/articles/s41467-025-67127-3?error=cookies_not_supported).

## Implementation order and parallel work

| Target | A deliverable | Teammates can do in parallel |
| --- | --- | --- |
| Nov 6 | Freeze chain-selection policy, residue schema, label convention, and validation allocation | Agree encoder input/output shapes and head contract |
| Nov 7 | Export mapped residues, masks, labels, and an initial real-data batch | Build encoder/pooling and head against the small batch |
| Nov 8 | Build covalent/spatial graphs; log exclusions and check neighbor/memory statistics | Run a short integration smoke run |
| Nov 9 | Process the selected dataset, freeze manifests, audit split and coordinate leakage | Train the milestone baseline |
| Nov 10 | Deliver dataset version, configuration, audit summary, and figures for the milestone | Report preliminary results and remaining limitations |

These are proposed work targets. A full PDB-REDO mirror may outlast the milestone setup; supervised processing must not depend on that mirror finishing. Do not start large AlphaFold jobs before confirming a GPU budget and the pilot protocol. Record model training cutoffs, template dates, and target deposition dates; disabling templates does not undo memorization from pretrained weights. Separate post-cutoff targets where feasible, and do not describe the whole benchmark as unseen by AlphaFold.

Proposed nested modules, created only as implemented:

```text
src/data/
  acquisition/pdb_redo/       # Current coordinate mirror
  preprocessing/
    sabdab2/                 # Selection and official/group splits
    structures/              # mmCIF parsing, altlocs, sequence mappings
    annotations/             # Contacts, completeness, accessibility
    pdb_redo/                # Chain manifests, redundancy, overlap exclusion
    export/                  # Versioned examples and adapter outputs
src/graphs/                  # Chemistry, neighbors, schema, serialization
```

Publish immutable artifact versions under `processed/` and `graphs/` on the SSD. Store small manifests/configuration in Git; sequence tables and large arrays remain external. Exports should include `examples.jsonl`, `residues` and `atoms` tables, full-sequence mappings, per-example graph arrays, sparse contacts, validity masks, and a quality report. Metadata is JSON/text; numerical arrays use a non-pickle format. Include source/version, relative paths, feature order, units, edge conventions, software versions, and checksums.

Run direct validation commands and a representative batch smoke check; do not add automated tests unless required or requested.

## Experiments that can support the claim

First compare the adapted WALLE/residue baseline, an atomic model from scratch, and the same atomic model pretrained on the audited PDB-REDO corpus. For CS224W, separately compare SurfBind with and without the atomic branch and its pretraining; keep original surface pretraining fixed. Add predicted structures only after those comparisons work.

Use residue-level epitope AUPRC as primary; distinguish average precision from trapezoidal PR area and adopt one implementation for every run. Also report F1/MCC with thresholds selected on validation, contact AUPRC where applicable, per-complex and pooled scores, label prevalence, and coverage. Keep test labels untouched during tuning. Resample antibody–antigen groups, rather than individual residues, for confidence intervals. Report surface-only versus all-residue metrics separately and stratify X-ray/EM, antibody type, missingness, and structural confidence.

The pitch is a shared, auditable dataset first; then a matched experiment showing whether fine atomic detail and pretraining add value when structural inputs become less ideal. Improvement is an empirical question, and a well-explained negative result would still identify which representation or preprocessing assumption failed.
