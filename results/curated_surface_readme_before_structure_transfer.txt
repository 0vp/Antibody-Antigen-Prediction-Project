# –: graph extensions for antibody-conditioned epitope prediction

Three-seed held-out macro AP is **0.2503 for the surface baseline, 0.2510 for residue–surface fusion, and 0.2435 for partner-conditioned refinement**. These results evaluate a curated AsEP **component pipeline**, not the complete published SurfBind system.

Residue–surface max GNN: +0.07 AP points versus baseline and +2.35 versus its MLP control; at least one adjusted interval includes zero, so the graph-specific improvement remains uncertain.

Partner-conditioned GNN: -0.68 AP points versus baseline and +0.48 versus its MLP control; this does not establish improvement over baseline.

## Held-out results

All five models use the same data, frozen PLMs, author patch-attention code, dense residue head, objective, initialization of shared modules, and training budget. AP is scikit-learn average precision, on a 0–1 scale. AP error bars are sample SD across three training seeds; F1/ROC-AUC columns show seed means. Checkpoints and F1 thresholds use validation only.

| Model | Parameters | AP ± seed SD | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Surface baseline | 199,723 | 0.2503 ± 0.0032 | 0.2078 | 0.6298 |
| Fusion MLP control | 355,245 | 0.2275 ± 0.0089 | 0.1784 | 0.6206 |
| Residue–surface max GNN | 355,245 | 0.2510 ± 0.0119 | 0.1932 | 0.6337 |
| Coupled MLP control | 317,099 | 0.2387 ± 0.0044 | 0.2165 | 0.6256 |
| Partner-conditioned GNN | 317,099 | 0.2435 ± 0.0110 | 0.2137 | 0.6436 |

The four comparisons were specified before confirmation. Intervals use 5,000 paired bootstrap draws of **136 exact-antigen sequence clusters**, after averaging each complex across seeds. The 98.75% marginal intervals provide nominal 95% Bonferroni coverage for this family of four. They do not account for homology between different sequences.

The protocol uses **+0.02 absolute AP versus baseline** as a practical feasibility reference. A positive mean alone does not establish a meaningful graph benefit; assess its size, matched-control change, and interval together.

| Comparison | Δ AP | Unadjusted 95% interval | Four-comparison interval |
|---|---:|---|---|
| Residue–surface max GNN − Surface baseline | +0.0007 | [-0.0209, +0.0228] | [-0.0270, +0.0288] |
| Residue–surface max GNN − Fusion MLP control | +0.0235 | [+0.0005, +0.0469] | [-0.0058, +0.0533] |
| Partner-conditioned GNN − Surface baseline | -0.0068 | [-0.0240, +0.0097] | [-0.0286, +0.0148] |
| Partner-conditioned GNN − Coupled MLP control | +0.0048 | [-0.0123, +0.0205] | [-0.0157, +0.0253] |

![Curated surface component results](results/asep_surface_report.png)

## What the baseline and improvements do

The baseline creates each protein's surface independently. Each point receives amino-acid/local-geometry features plus its owner's frozen residue PLM feature. FPS and local max pooling form patches. The authors' unchanged SurfFormer Encoder exchanges geometry-biased patch information and antibody context. Three-neighbor interpolation with inverse-squared-distance weights gives every antigen residue patch context; a dense head combines it with that residue's PLM feature to predict its epitope score.

**1. Residue–surface fusion.** Sparse points and patch pooling compress residue information before patch attention; the common baseline's final per-residue PLM skip does not exchange explicit residue-neighbor information back into that surface representation. We pool point features into their owner residues, apply two residual graph updates, and return the residue context to points and the dense head. [AtomSurf](https://arxiv.org/abs/2309.16519) motivates learned communication between graph and surface representations. The final graph uses **channelwise max reduction**, adapted from [GraphSAGE](https://arxiv.org/abs/1706.02216), to retain strong neighbor channels that averaging could dilute. Our `SAGEConv(aggr="max", project=False)` omits the original GraphSAGE pooling variant's pre-pooling projection; it is an adaptation, not an exact reimplementation. The fusion MLP control keeps incidence pooling, gates, and exactly the same parameter count while removing neighbor exchange.

**2. Partner-conditioned graph refinement.** Patch attention already supplies antibody context, but the baseline's full residue representations do not repeatedly update structural neighbors after receiving that context. Two rounds interleave within-partner mean GraphSAGE updates with bidirectional feature-only antibody–antigen attention. [EpiFormer (2026 preprint)](https://arxiv.org/abs/2606.04154) motivates this early, repeated partner conditioning. The coupled MLP control retains both attention directions, update rounds, and exact parameter count, replacing only graph aggregation. No true contact edges or cross-partner distances enter either model. These are research-backed adaptations; literature-wide novelty is not established.

The source paper already aggregates nearby-residue chemistry. The contribution here is explicit residue connectivity and graph/surface communication beyond that local chemistry. Models train from scratch over frozen sequence embeddings; learned fusion gates start at **0.5** in the final experiment. Optional zero-gate insertion remains available but is not the final initialization.

## Data, checks, and secondary evidence

The [AsEP 1.2.0 release](https://zenodo.org/records/11495514) supplies curated antibody CDR nodes, antigen surface nodes, within-partner graphs, 512D antibody and 480D antigen PLMs, and 4.5Å contact labels. Strict, label-blind geometry/mask mapping retains **1,151 train / 140 validation / 137 test** examples from 1,723; 295 are excluded before prediction. The original epitope-group membership is preserved and every model uses the same retained cohort. This is a filtered cohort, not the complete release benchmark or a homology-separated split.

**Behavioral smoke checks: 190/190 passed.** The suite checks label exclusion, partner conditioning, independent rigid transformations, point/residue/patch permutations, gradients, matched parameter counts, gate behavior, batch padding/isolation, and batched-versus-single numerical equivalence. Passing smoke checks establishes implementation behavior, not biological effectiveness.

Two test PDB accessions appeared in the historical pilot. The predeclared exclusion analysis retains 135 complexes; the unseen-exact-antigen analysis retains 121, without removing homologs.

| Model | AP: 135 excluding prior-pilot PDBs | AP: 121 unseen exact antigens |
|---|---:|---:|
| Surface baseline | 0.2521 | 0.2588 |
| Fusion MLP control | 0.2297 | 0.2386 |
| Residue–surface max GNN | 0.2535 | 0.2571 |
| Coupled MLP control | 0.2412 | 0.2491 |
| Partner-conditioned GNN | 0.2460 | 0.2509 |

Saved-probability diagnostics also separate residues that own a sampled surface point from those that do not. Values below are conditional macro AP; parentheses give eligible complex counts. The groups have different prevalence, so compare **model changes within each column**, not AP levels across columns. These are descriptive subgroup analyses, not causal mechanism tests.

| Model | Owns sampled point | No sampled point |
|---|---:|---:|
| Surface baseline | 0.2834 (136) | 0.2543 (134) |
| Residue–surface max GNN | 0.2792 (136) | 0.2520 (134) |
| Partner-conditioned GNN | 0.2760 (136) | 0.2449 (134) |

## Validation iterations and practical limits

The early mean-aggregation fusion did not consistently beat its matched MLP. Opening the residual gates helped optimization but still produced mixed graph/control results. We selected max aggregation using validation only, then froze source hashes, data hashes, all five variants, seeds 7/17/27, the 24-epoch budget, and four contrasts before these confirmation predictions. Below are development AP values, not independent held-out gains.

| Validation seed | Mean fusion, gate 0.5 | Matched MLP, gate 0.5 | Max fusion, gate 0.5 |
|---|---:|---:|---:|
| 7 | 0.4679 | 0.4770 | 0.5099 |
| 17 | 0.4682 | 0.4603 | 0.5378 |

Training-only graph diagnostics found that 35.6% of positive residues with incoming neighbors have a majority-negative neighborhood. This motivates testing less averaging, but does not prove why the max model behaves as it does.

Surfaces use uniform 3.1Å atom spheres, sparse angular sampling, **128 antigen / 64 antibody points**, **16 / 8 patches**, and Euclidean neighborhoods. `x_native25` contains 21 amino-acid indicators and four distance statistics. This does not reproduce SurfBind's SDF surfaces, geodesics, dMaSIF, or generative surface pretraining. All variants use a shared stronger PLM/dense decoder control, so these scores cannot be compared directly to the paper's reported benchmark numbers. The combined two-extension model and RL are not tested here.

The original 48-complex pilot did not improve its baseline and used heuristic chain selection; an audit found mismatched Fab copies in 1ahw and 4qnp. Its reused test set and synthetic tasks are exploratory debugging evidence. The exact previous README is archived in [pilot_legacy_report.txt](results/pilot_legacy_report.txt); its scores are not pooled with this confirmation.

## Reproduce

From a clean PowerShell workspace:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements-smoke.txt
git clone https://github.com/smiles724/VQMAE.git tmp/reference-vqmae
git -C tmp/reference-vqmae checkout feba362c7d4a19372ecbde445769f7ab4c3cebb0
$env:PYTHONPATH='src'
.venv/Scripts/python.exe -m gnn_extensions.asep_download
.venv/Scripts/python.exe -m gnn_extensions.asep_data --split-method epitope_group
```

Surface preprocessing also needs the pinned structure-archive member. Copy it with verified preexisting-file handling:

```powershell
@'
from pathlib import Path
from zipfile import ZipFile
from gnn_extensions.asep_data import contained_path, copy_exclusive
member = 'asepv1.2.0/structures.tar.gz'
destination = contained_path(Path('data/raw/asep_archive'), member)
with ZipFile('data/raw/asep-dataset.zip') as archive:
    info = archive.getinfo(member)
    with archive.open(info) as stream:
        copy_exclusive(stream, destination, info.file_size)
'@ | .venv/Scripts/python.exe -
.venv/Scripts/python.exe -m gnn_extensions.asep_surface_data
.venv/Scripts/python.exe -m pytest -q --junitxml=results/smoke_tests_curated_surface.xml
```

Use the unchanged master protocol for all three shards. This loop runs them sequentially; separate terminals can run the same shard commands concurrently.

```powershell
$shared = @('-m', 'gnn_extensions.asep_experiment', '--phase', 'confirm', '--surface', '--batched',
    '--protocol', 'results/asep_surface_frozen_protocol.json',
    '--variants', 'baseline', 'fusion_mlp', 'graph_fusion', 'coupled_capacity', 'coupled_graph',
    '--seeds', '7', '17', '27', '--epochs', '24', '--dim', '64', '--features', 'plm',
    '--batch-size', '8', '--lr', '.001', '--weight-decay', '.001', '--eval-every', '2',
    '--checkpoint-dir', 'results/checkpoints/asep_surface_confirm')
foreach ($shard in 0..2) {
    & .venv/Scripts/python.exe @shared --seed-shard $shard --output "results/asep_surface_confirm_$shard.json"
}
.venv/Scripts/python.exe -m gnn_extensions.asep_merge --protocol results/asep_surface_frozen_protocol.json --output results/asep_surface_confirmation.json results/asep_surface_confirm_0.json results/asep_surface_confirm_1.json results/asep_surface_confirm_2.json
.venv/Scripts/python.exe -m gnn_extensions.asep_report results/asep_surface_confirmation.json --prefix results/asep_surface_report --require-complete
.venv/Scripts/python.exe -m gnn_extensions.asep_diagnostics --runs results/asep_surface_confirmation.json --output results/asep_surface_diagnostics.json
.venv/Scripts/python.exe -m gnn_extensions.asep_graph_diagnostics
```

The engine checks the frozen source and dataset SHA256 values before confirmation. Seeds use AdamW, learning rate 0.001, weight decay 0.001, size-bucketed batches of eight, and identical residue BCE + soft-patch BCE objectives. The author's pinned source is a Surface-VQMAE precursor with later modifications, not a verified complete KDD 2026 release. This provides substantive PyG implementation and controlled evidence for the surface model; course-specific novelty credit still requires approval.

Artifacts: [frozen protocol](results/asep_surface_frozen_protocol.json), [raw 15-run confirmation](results/asep_surface_confirmation.json), [summary JSON](results/asep_surface_report.json), [CSV](results/asep_surface_report.csv), [diagnostics](results/asep_surface_diagnostics.json), [surface data manifest](results/asep_surface_data_manifest.json), and [JUnit checks](results/smoke_tests_curated_surface.xml). Raw datasets, upstream checkouts, and checkpoints stay local and are ignored by Git.
