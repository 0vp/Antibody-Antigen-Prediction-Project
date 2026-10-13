# –: graph extensions for antibody-conditioned epitope prediction

Two implemented alternatives improved held-out mean AP from **0.3459 to 0.3750 (ProteinMPNN) and 0.3748 (PST)**. Both beat the common baseline in all three training seeds. These are observed gains of about **2.9 AP points**, exceeding the predeclared +2-point practical reference. Ordinary 95% intervals exclude zero, but the six-comparison adjusted intervals include zero: the evidence is promising, not conclusive superiority.

This is a portable **surface component pipeline**, not a complete reproduction of published SurfBind. Results cannot be compared directly with the paper's benchmark scores. The two extensions are separate alternatives; their gains cannot be added together.

## How the baseline works

Each protein's approximate surface is built independently. Surface points receive amino-acid/local-distance features and their owning residue's frozen protein-language-model (PLM) embedding. Farthest-point sampling and max pooling compress points into patches. The authors' SurfFormer Encoder exchanges geometric patch context and antibody information. Three-neighbor inverse-squared-distance interpolation returns patch context to every antigen residue. A dense head combines that context with the residue's sequence embedding and predicts an epitope probability.

The component baseline already uses 3D geometry, amino-acid features, antibody conditioning, and a dense PLM skip. Its native25 input contains 21 owner amino-acid indicators and four local surface-distance statistics, with chemistry mixed through patch pooling. The published pipeline also explicitly aggregates nearest-residue chemistry. Our hypotheses concern two related representation gaps in this particular implementation.

## Limitation 1: fine backbone context is only represented indirectly

Sparse surface patches compress local shape before the final residue prediction. Our common baseline has no separate pretrained residue representation derived from the complete N/CA/C/O backbone.

**Implemented solution: an antigen-side ProteinMPNN adapter.** The frozen ProteinMPNN encoder exchanges messages among 48 neighboring backbone residues, producing 128 structural features per residue. We encode the isolated full antigen, select the existing prediction nodes, append a backbone-validity flag, and fuse these features with the baseline's residue and patch context through a small gated residual adapter before the fine head. Missing complete backbones receive zeros and a missingness flag; no complex is excluded. No antibody–antigen pose, true contacts, or labels enter this encoder.

[ProteinMPNN (Science, 2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9997061/) supports learning reusable structural representations through backbone message passing. Our contribution is this antigen-side adapter and its controlled evaluation. SurfBind's Figure 1 already lists ProteinMPNN among possible antibody structure encoders, so we do not claim to introduce ProteinMPNN to the paper for the first time.

A matched capacity control adds the same adapter using a fixed projection of existing sequence features. A second control uses a frozen random ProteinMPNN with the same architecture. The pretrained method has higher mean AP than both, but those differences remain uncertain. A separate development ablation of full versus selected-residue backbone context was mixed across seeds; it does not prove that omitted interior residues cause the improvement.

Code: [feature extraction](src/gnn_extensions/mpnn_features.py), [adapter](src/gnn_extensions/mpnn_surface.py), [training](src/gnn_extensions/mpnn_surface_experiment.py). An independently tested [PyG encoder port](src/gnn_extensions/mpnn_pyg_encoder.py) matches official encoder states; the reported feature caches were extracted with the official encoder.

## Limitation 2: the sequence embedding's attention is not conditioned on 3D neighbors

The baseline adds structural information through its surface branch, while its frozen ESM-2 features are computed from sequence alone. Residues distant in sequence but adjacent in the folded protein cannot explicitly condition the PLM's internal attention through a spatial graph.

**Implemented solution: PST graph-conditioned PLM features.** We construct an antigen graph joining observed CA atoms less than 8 Å apart. The frozen Protein Structure Transformer uses GIN neighborhood representations to condition query/key/value projections inside its pretrained ESM-2 attention blocks. Its 480D embeddings replace the antigen sequence features in both the point-owner and dense residue paths. Antibody features and the task architecture stay the same.

[PST (2024 preprint)](https://arxiv.org/abs/2401.14819) and its [official implementation](https://github.com/BorgwardtLab/PST) motivate this integration. We use the structure-only-pretrained 12-layer checkpoint. Full SEQRES tokens are retained; missing CA positions are isolated graph nodes. The frozen encoder has 58.4 million parameters, so unchanged trainable parameter count does not imply unchanged preprocessing cost.

Controls use the same checkpoint with the graph branch bypassed (`none`) or with its unary structural transformations active but all neighbor edges removed (`empty`). Graph-conditioned features improve over both in mean AP. The empty graph is outside the graph pretraining distribution and performs poorly; that comparison alone is not a clean proof of the causal value of topology. Sequence-only extraction is numerically close to cached ESM-2 but not bitwise identical; both references remain reported. Raw-input runtime parity was audited separately, without establishing why the fitted sequence-only scores differ.

Code: [graph and features](src/gnn_extensions/pst_features.py), [training](src/gnn_extensions/pst_surface_long_v2_experiment.py), [tested batch adapter](src/gnn_extensions/pst_surface_runtime.py).

## Frozen external confirmation

The model heads train on **898 AsEP complexes**, with **253 separate exact-antigen-group validation complexes** for checkpoint and F1-threshold selection. A new temporal cohort supplies **41 development / 102 confirmation complexes**, grouped into **30 / 69 exact-antigen sequences**, with no exact-antigen overlap between those two partitions. Development informed candidate selection; its scores are exploratory.

All seven conditions, seeds **7/17/27**, 24-epoch budgets, checkpoint hashes, input hashes, thresholds, and six comparisons were frozen before confirmation scoring. The inference engine scored every one of the 102 complexes for every selected checkpoint, once, using one CPU thread. All conditions share the objective, task initialization scheme, optimizer, size-bucketed batches of eight, and checkpoint rule. ProteinMPNN adds a frozen structural encoder and 20,931 trainable adapter parameters; PST adds frozen feature-extraction cost.

AP is scikit-learn average precision, macro-averaged across complexes. The SD column describes three training seeds; it is not a confidence interval. F1 thresholds come from inner validation only.

| Condition | Trainable parameters | AP mean ± seed SD | ROC-AUC | F1 |
|---|---:|---:|---:|---:|
| Surface baseline | 199,723 | 0.3459 ± 0.0087 | 0.6471 | 0.2925 |
| Extra sequence capacity | 220,654 | 0.3603 ± 0.0149 | 0.6600 | 0.2967 |
| Frozen random ProteinMPNN | 220,654 | 0.3609 ± 0.0108 | 0.6696 | 0.2852 |
| **Pretrained ProteinMPNN adapter** | 220,654 | **0.3750 ± 0.0216** | **0.6717** | 0.3040 |
| PST sequence branch only | 199,723 | 0.3502 ± 0.0164 | 0.6450 | 0.2826 |
| PST unary structural control | 199,723 | 0.3167 ± 0.0122 | 0.6219 | 0.2833 |
| **PST with antigen graph** | 199,723 | **0.3748 ± 0.0172** | 0.6525 | **0.3045** |

Paired intervals average the three seed APs within each complex, then resample whole exact-antigen clusters 5,000 times. The six-comparison intervals use Bonferroni-adjusted 99.1667% marginal bounds. These describe cohort sampling variation, excluding training and model-search uncertainty. Exact-sequence grouping does not establish homology independence.

| Predeclared comparison | Δ AP | Ordinary 95% interval | Six-comparison interval |
|---|---:|---|---|
| ProteinMPNN − baseline | **+0.0292** | [+0.0078, +0.0503] | [-0.0008, +0.0577] |
| ProteinMPNN − capacity control | +0.0148 | [-0.0025, +0.0345] | [-0.0077, +0.0428] |
| ProteinMPNN − random GNN | +0.0141 | [-0.0042, +0.0357] | [-0.0103, +0.0451] |
| PST graph − baseline | **+0.0290** | [+0.0041, +0.0544] | [-0.0029, +0.0652] |
| PST graph − sequence branch | +0.0247 | [+0.0017, +0.0494] | [-0.0058, +0.0583] |
| PST graph − unary control | +0.0582 | [+0.0228, +0.0913] | [+0.0100, +0.1030] |

Neither baseline comparison establishes a population gain greater than +0.02 throughout its uncertainty interval. ProteinMPNN and PST beat baseline in all three seeds; PST versus its sequence-only arm is positive in two of three. An independent saved-file audit verified all 21 checkpoints × 102 prediction rows, every metric, all six intervals, and 70 bound hashes without running inference again.

![Frozen confirmation results](results/structure_transfer_confirmation_report_v2.png)

## Data quality and interpretation

The new cohort uses SAbDab paired Fab instances with one protein antigen, X-ray resolution ≤3.5 Å, and authoritative PDB initial release from 2025 onward, excluding all original AsEP PDB accessions. Strict geometry and canonical-sequence eligibility is label blind. Martin AbM CDRs, own-Fab surface occlusion, full variable-region antibody embeddings, full antigen embeddings, and 4.5 Å heavy-atom contact labels are retained consistently. No label-based positive-example filtering is used.

These are new complexes, not necessarily unseen proteins. **One confirmation antigen sequence (`pdb_00009lf5-C-D`) exactly matches AsEP sequences**, including 14 inner-training complexes. Different sequences can still be homologous. Temporal PDB filtering does not establish absence from sequence/structure foundation-model pretraining.

A separately labeled [post-hoc saved-prediction sensitivity](results/structure_transfer_posthoc_exact_antigen_exclusion.json) removes that one complex, leaving 101 complexes / 68 groups. ProteinMPNN and PST baseline gains remain +0.02931 and +0.03002 AP, respectively, positive in all three seeds. This checks dependence on the known exact sequence; it does not replace the primary 102-complex analysis or upgrade its significance.

Surface preprocessing uses 128 antigen / 64 antibody points, 16 / 8 patches, uniform 3.1 Å atom spheres, sparse angular sampling, and Euclidean neighborhoods. It does not reproduce SurfBind's SDF surfaces, dMaSIF/geodesics, or VQ masked surface pretraining. The task baseline uses a shared PLM/dense head. Report these as improvements to this component baseline, not improvements over the complete published system.

The development scores were baseline **0.4276**, ProteinMPNN **0.4587**, and PST **0.4501**. An antibody-swap development diagnostic lowered ProteinMPNN AP by 0.0449, supporting useful partner dependence without proving biological specificity. Full-versus-selected-backbone development AP was 0.4587 versus 0.4413, with mixed seed effects and an interval crossing zero.

Earlier scratch GNN extensions did not provide reliable baseline improvements. Their old 137-complex confirmation and prior README are preserved in [the historical report](results/curated_surface_readme_before_structure_transfer.txt); those scores are not pooled with this new cohort. A GearNet PyG port also passed encoder parity checks, but has no task-level gain claim. No combined ProteinMPNN+PST model or RL extension was evaluated.

## Checks, rubric, and reproduction

**383/383 smoke and behavioral tests passed**, with zero failures/errors/skips. Checks cover label exclusion, feature/node alignment, batching, gradients, geometric and permutation behavior, official/PyG encoder parity, matched controls, checkpoint selection, frozen execution, and metric/interval validation. A passing smoke suite verifies software behavior; it is not a predictive score.

The Project 1 rubric permits a substantial application with comprehensive analysis instead of a globally novel GNN. The project contribution is two antigen-side integrations, PyG implementation, controls, three-seed evaluation, and an audited temporal confirmation. Both methods address related structural-representation gaps through distinct interventions. The final explanatory blog and reproducible Colab remain deliverables; this experiment does not guarantee a grade or establish literature-wide novelty.

The workspace contains local structures, processed caches, official checkouts, pretrained weights, and selected checkpoints, ignored by Git. The frozen protocol binds their exact SHA256 values. The historical report retains the original AsEP/surface setup commands. Optional pretrained dependencies are recorded in `requirements-pretrained.txt`.

```powershell
$env:PYTHONPATH='src'
.venv/Scripts/python.exe -m pytest -q --junitxml=results/smoke_tests_reproduction.xml
# Recompute metrics and render from saved predictions; no model execution.
.venv/Scripts/python.exe -m gnn_extensions.structure_transfer_report --prefix results/structure_transfer_reproduction
```

The actual one-shot confirmation used:

```powershell
.venv/Scripts/python.exe -m gnn_extensions.frozen_confirmation --protocol results/structure_transfer_frozen_protocol.json --protocol-sha256 79329d5db0f0384f71a2abafd0ef2d27b5030cf16efbc5e6983cf4a131682d4d
```

Its completed receipt intentionally prevents rerunning or overwriting confirmation in this workspace. Reproductions must preserve the original evidence and cannot turn an already-inspected cohort into a new test set. Training entry points and all selected artifact paths/configuration are recorded in the frozen protocol.

Artifacts: [frozen protocol](results/structure_transfer_frozen_protocol.json), [completion receipt](results/structure_transfer_confirmation_attempt.json), [all saved predictions](results/structure_transfer_confirmation_predictions.json), [summary and intervals](results/structure_transfer_confirmation_summary.json), [CSV](results/structure_transfer_confirmation_report_v2.csv), [independent audit](results/structure_transfer_independent_saved_audit.json), [rubric/literature review](results/structure_transfer_rubric_literature_review.json), and [383-check JUnit](results/smoke_tests_structure_transfer_frozen.xml).
