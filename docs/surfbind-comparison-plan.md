# Pretraining verification and the SurfBind comparison

November 21, 2026. Covers the completed pretraining run `no-code-11807855`, the defects
found while verifying it, and the experiment design needed to compare this project's
method against the paper it derives from.

The paper is **SurfBind**: Wu, Xuan, Leskovec, Choi and Li, *Deciphering Fingerprints of
3D Molecular Surfaces for Accurate Epitope Prediction*, KDD '26,
[10.1145/3770855.3818825](https://doi.org/10.1145/3770855.3818825), in `research/`.

## 1. The completed pretraining run

Job `11807855` finished 100,000 steps in **8 h 23 m**, exit 0, on one A100 80 GB in
`main`. It ran with `code_loss_weight = 0` and `lambda_vq = 0`, which removes both the
masked-code objective and the quantiser loss from the total.

| | Run `full-11710024` (Nov 14) | Run `no-code-11807855` |
| --- | ---: | ---: |
| Wall clock | 60.2 h | **8.4 h** |
| GPU busy fraction | 16.7% | **87.7%** |
| GPU utilisation, median | 0% | **86%** |
| Mean data wait per step | 1.269 s | **0.026 s** |
| Mean power | 127 W | 265 W |
| Loader workers | 2 | 7 |
| Best validation total | 8.068 at step 10,000 | **5.455 at step 99,000** |
| Patch-to-region top-1 | 0.3784 | **0.5625** |
| Geometry loss | 2.652 | **2.200** |
| Curvature loss | 0.00759 | **0.00378** |
| Chemistry loss | 0.02796 | **0.01681** |

Every validation component is better, and unlike the earlier run the best checkpoint is
the **last** one rather than step 10,000. Removing the collapsed code branch stopped it
dragging the total upward, and geometry no longer plateaus at step 10,000: it keeps
falling to the end. Alignment reaches 5,170 times its 0.0109% chance level.

Integrity checks pass: logged steps are strictly monotonic, with no duplicates and none
missing; the quantisation and code terms are computed and logged but excluded from the
total, which reconciles exactly (14.47 = 9.40 contrastive + 5.07 reconstruction at
initialisation). Peak memory 56.1 GiB on an 80 GB card.

**The run is healthy and the checkpoint is usable.** Two caveats for reporting. The
cosine schedule reaches zero at step 100,000, so the flat tail is schedule-limited and
does not establish capacity saturation. Gradient clipping was active at every logged
step (median norm 10.81 against a clip of 5.0), so the effective learning rate was
roughly halved throughout; that is unchanged from previous runs and is a tuning question,
not a fault.

### The transfer path is now correct

The interaction-head branch as originally pushed loads a pretrained encoder with
`load_state_dict(..., strict=False)` and only prints the missing and unexpected counts.
Against the real checkpoint that silently loads **zero** tensors: the pretraining export
uses `atomic_encoder.*` keys and the supervised encoder expects `atoms.*`, with no name
in common. Any transfer experiment run against that code would have compared a random
encoder with a random encoder.

The working copy in `~/CODE/project-audit-505d17a` already fixes this: it detects the
`atomic_encoder.` prefix, reads the sibling `config.json` to rebuild the matching atomic
architecture, and loads with `strict=True` so a mismatch fails loudly. Verified directly
against `no-code-11807855/model.pt`: **47 of 47 checkpoint tensors load**, and 50 of 57
encoder tensors differ from a fresh initialisation (the 7 that match are deterministic
buffers). The fix must reach `main` before the branch is merged, or the bug returns.

## 2. Defects and risks

**P1 — None of the working code is in git.** The pretraining changes live only in
`~/CODE/project-audit-505d17a` and the ablation harness only in
`~/CODE/full-ablation-11807855`. Neither is a repository. This is the same failure that
nearly lost the Nov 14 work, now covering a run that cost 8 GPU-hours and the only
correct version of the transfer path.

**P1 — The current supervised comparison is pilot-scale.** `full_ablation_job.sh` runs
on `human-protein-pilot.json`: 3 id groups, 96 training complexes, 9 validation and 48
test, at `--width 64 --epochs 5 --batch-size 2`. The full release on disk holds
**4,659 / 518 / 973** complete examples. SurfBind's own ablation separates pretraining
variants by 0.014–0.034 AUC-ROC. Detecting a difference that small in paired
per-example scores needs roughly 300 test complexes at 80% power, assuming a per-example
standard deviation near 0.12 — an estimate, but the right order. **48 complexes cannot
support a transfer claim in either direction**, and a null result from this cohort must
not be read as "pretraining does not help".

**P2 — Three deviations from the paper's method.** They matter because we are comparing
against it.

| Setting | SurfBind | This project |
| --- | --- | --- |
| Masked-token replacement | VQ code sampled by **Gumbel-Softmax**, with a **KL term to a uniform prior** over the codebook | hard nearest-neighbour VQ, straight-through, commitment loss only |
| Patch downsampling ratio | 0.01–0.1 (reported robust across that range) | **0.2** |
| Codebook size | 10 / 1,000 / 10,000 tested; reports benefit from more vectors | 1,024 |
| Masking ratio | 50–70% optimal | 50% ✓ |
| BCE label | heavy atom within 4 Å | 4 Å ✓ |

The KL-to-uniform-prior term is precisely the mechanism that stops a codebook
collapsing, and our implementation omits it. That is the most likely cause of the
28-of-1,024 collapse seen in `full-11710024`, and it means **the current run disables a
component rather than reproducing it**. The downsample ratio is 2–20× outside the range
the paper tested.

**P2 — Our metrics do not line up with the paper's.** We report AUPRC, F1 and MCC;
SurfBind reports AUC-ROC, AUC-PR, BAcc and F1. More consequentially, SurfBind
**discards buried residues**, scoring only residues above a 15% relative solvent
accessible surface area threshold. We score by completeness policy (`observed` /
`strict`), not RSA. Numbers computed under the two protocols are not comparable.

## 2a. The pilot result, and what it already tells us

Jobs `11807858`, `11807859` and `11807863` completed after this section was first
drafted. Macro AP on the 48 held-out human-protein complexes, frozen encoders, one
training seed:

| Model | Macro AP | Pooled AP | F1 | MCC |
| --- | ---: | ---: | ---: | ---: |
| **Surface, pretrained attention** (the paper's blocks) | **0.2907** | 0.2196 | 0.2746 | 0.2022 |
| Surface, random initialisation | 0.2828 | 0.2115 | 0.2853 | 0.2134 |
| Atomic, 100k, code losses disabled (`no-code-11807855`) | 0.2658 | 0.2004 | 0.2715 | 0.2067 |
| Atomic, 100k, original objective (`full-11710024`) | 0.2606 | 0.2020 | 0.2587 | 0.1986 |
| Atomic, random initialisation | 0.2547 | 0.1894 | 0.2712 | 0.1900 |
| Atomic, 10k, original objective | 0.2529 | 0.2013 | 0.2726 | 0.2074 |
| ESM only | 0.2291 | 0.1727 | 0.2432 | 0.1503 |

Paired differences for our best arm, resampling 26 antigen groups 5,000 times:

| Comparator | Difference | 95% interval |
| --- | ---: | --- |
| Atomic, 100k, original objective | +0.0052 | [-0.0080, +0.0211] |
| Atomic, random initialisation | **+0.0111** | **[-0.0055, +0.0323]** |
| Surface, pretrained attention | -0.0249 | [-0.0511, +0.0078] |

Three things follow, all provisional at this sample size.

**Our atomic pretraining shows no detectable transfer.** Against a random encoder of the
same architecture the gain is +0.0111 with an interval spanning zero. This agrees with
the November 19 probe analysis, where a random encoder matched both checkpoints on
residue identity at every training-set size. Disabling the code and VQ losses helped by
+0.0052, also not significant, so the dramatically healthier pretraining curves in
section 1 have **not** translated into downstream gain.

**The surface branch beats the atomic branch.** A *randomly initialised* surface model
(0.2828) scores above our best pretrained atomic model (0.2658). Since the surface
representation is the paper's approach and the atomic encoder is ours, this is the
central comparison and it currently favours the paper.

**Pretraining helps the surface branch little too** (0.2907 against 0.2828), which is
hard to reconcile with SurfBind's reported +0.048 AUC-ROC from pretraining and points
back at the protocol differences in section 2 as much as at the models.

Every interval here spans or nearly spans zero at n = 48 with one seed. These results
rank the arms consistently but cannot settle any of the differences, which is exactly
the power problem flagged above. They should steer the next experiments, not the report.

## 2b. Measured: the paper's RSA filter is most of why the numbers differ

SurfBind scores only antigen residues above 15% relative solvent accessibility. Applying
that filter to 250 of our test complexes, with RSA computed as `residue_sasa` over the
Tien et al. 2013 theoretical maxima:

| | Unfiltered | RSA ≥ 15% |
| --- | ---: | ---: |
| Scored antigen residues | 63,446 | **39,220** (61.8% retained) |
| Epitope positives | 4,044 | 3,482 |
| **Positive rate** | **6.37%** | **8.88%** |

Two consequences, both material for the report.

**Average precision is not comparable across the two populations.** AUC-PR rises with
the positive rate by construction, and the filter raises it by a factor of 1.39. Part of
the distance between our 0.18 and SurfBind's reported 0.3057 is this, not model quality.
Any table putting the two side by side has to state which population each was computed
over, and ours should be reported both ways.

**The filter discards 13.9% of real epitope residues.** 562 of 4,044 positives sit below
15% RSA, so the protocol treats about one epitope residue in seven as unscoreable rather
than as a negative. That is a defensible choice — a buried residue is not a realistic
antibody target — but it is a choice, and it makes the task easier in a way the headline
number does not show.

Every antigen residue in the sample had a canonical type, so none were kept through the
unknown-residue fallback.

## 2c. The WALLE baseline is not what the paper's table implies

WALLE comes from **AsEP** (Liu, Denzler, Chen, Martin and Paige, NeurIPS 2024 Datasets
and Benchmarks Track, arXiv:2407.18184; code at `github.com/biochunan/AsEP-dataset`,
MIT). It is a two-tower graph autoencoder: two independent GCN branches, no
cross-attention and no antibody-antigen message passing, meeting only in an inner-product
bipartite decoder that scores every CDR-residue by antigen-residue pair.

Three findings that change how we should treat it.

**SurfBind's WALLE row is a retraining, not AsEP's published result.** AsEP reports, on
its own epitope-ratio split, MCC 0.305 and AUC-ROC 0.695; SurfBind's table reports
AUC-ROC 70.83 / AUC-PR 18.05 / BAcc 69.46 / F1 34.17 on *its* split under *its* protocol.
Nothing in either source says how that retraining was configured. We cannot treat the
SurfBind row as an independently established WALLE number.

**The headline AsEP number needs embeddings that are not in their release.** MCC 0.305
is the GCN + AntiBERTy + ESM2-650M row. The published AsEP dataset ships 480-dimensional
ESM2-35M features, which correspond to MCC 0.264. A reimplementation from the released
data reproduces the lower figure.

**WALLE needs AntiBERTy for the antibody side, and we have only ESM2.** AsEP's own
ablation puts ESM2-on-both-sides at MCC 0.196 against 0.264 for AntiBERTy + ESM2, so
running WALLE on our features starts it roughly 26% of MCC below its own configuration.
That handicap belongs in any table we publish, or the comparison reads as a win we did
not earn.

Two smaller contract mismatches: WALLE defines a contact at **4.5 Å** where our labels
use 4 Å, and it restricts the antibody graph to AbM-definition CDR residues and the
antigen graph to residues with RSA > 0.

## 3. What our method is, relative to the paper

Worth stating plainly before designing the comparison, because it defines the claim.

Shared with SurfBind: patch-level surface modelling, a patch Transformer with
RBF-distance relative positional bias and sinusoidal absolute positions, masked-patch
pretraining with geometry, curvature and chemistry decoding targets, and a
binder-conditioned cross-attention head.

**Ours and not in the paper:** the masked patch is rebuilt from the **atomic
neighbourhood beneath it**, and a patch-to-atom InfoNCE objective aligns surface patches
with their atomic regions. SurfBind replaces a masked patch with a sampled codebook
vector; we replace it with an atomic region embedding, which makes the pretext task an
explicit atoms-to-surface operator and is what lets the *atomic* encoder be the thing
that transfers. That is the contribution to defend, and the experiments must isolate it.

## 4. Experiment design

### 4.1 The comparability problem

SurfBind's Table 1 reports AUC-ROC 81.62, AUC-PR 30.57, BAcc 76.98, F1 42.95 on their
SAbDab test split; the strongest antibody-specific baseline, WALLE, scores 70.83 /
18.05 / 69.46 / 34.17. Those numbers come from a split built by MMseqs2 clustering at
30% identity with super-cluster rules for multi-binder antigens (4,572 / 548 / 411),
with the RSA ≥ 15% filter applied. **We cannot place our number beside theirs** without
matching that protocol. Two tracks, run both.

### 4.2 Track A (primary) — everything retrained on our split

All methods trained and scored on the published SAbDab2 `abag_split.csv`
(4,659 / 518 / 973), identical features, identical label policy, metrics reported both
with and without the RSA ≥ 15% filter so the filter's effect is visible rather than
assumed. Report AUC-ROC, AUC-PR, BAcc, F1 — the paper's four — plus MCC.

Arms:

1. **WALLE** retrained on our split. The nearest antibody-specific published baseline
   and the one the proposals already commit to. Currently unimplemented.
2. **ESM-only** — sequence features, no structure. Lower bound.
3. **Our head, random atomic encoder** — the no-pretraining control, same architecture
   and parameter count as the pretrained arm.
4. **Our head + pretrained atomic encoder, frozen** — the headline transfer number.
5. **Our head + pretrained atomic encoder, fine-tuned** — usually the stronger transfer
   protocol and worth the extra run.
6. **Surface baseline** — the existing non-pretrained surface arm.

Arms 3 and 4 differing by more than noise is the entire transfer claim. The probe work
in the Nov 19 analysis found no evidence of transfer on cheap linear probes (a random
encoder matched both checkpoints on residue identity at every training-set size), so
arm 3 is not a formality — it is the result most likely to be negative, and it must be
run at full scale before anything is concluded.

### 4.3 Track B (secondary) — protocol-matched positioning

Rebuild the paper's split as closely as it is described: MMseqs2 at 30% identity,
single-binder antigen clusters assigned to validation and test by super-cluster,
multi-binder super-clusters split 40/30/30, target sizes 4,572 / 548 / 411. Apply the
RSA ≥ 15% filter. Report our best arm on that split as a single clearly-labelled row
positioned against the published Table 1, stating explicitly that the split is a
reconstruction and that the comparison is indicative, not a reproduction. Do not merge
this row into the Track A table.

### 4.4 The pretraining ablation ladder

SurfBind's own ladder is SurfFormer alone 0.768 → vanilla MAE pretraining 0.802 → with
VQ 0.816, and the chemistry pretext task is worth +0.033 AUC-ROC. Mirror it, which both
tests their claims and isolates our addition:

| Run | Pretraining objective | Tests |
| --- | --- | --- |
| L0 | none (random encoder) | baseline |
| L1 | geometry + curvature only | their "vanilla MAE" rung |
| L2 | L1 + chemistry | their +0.033 chemistry claim |
| L3 | L2 + contrastive patch↔atom | **our contribution** |
| L4 | L3 + VQ as the paper formulates it | their +0.014 VQ claim |

`no-code-11807855` is L3. L4 needs the quantiser rewritten to the paper's formulation —
Gumbel-Softmax sampling with a KL term to a uniform prior — not the hard VQ plus
commitment loss that collapsed. Running L4 against the existing collapsed-VQ run
(`full-11710024`) also gives a clean statement about *why* it collapsed, which is a
genuine finding worth a paragraph in the report.

L1 and L2 are each an 8-hour A100 job at current throughput, so the ladder is about 32
GPU-hours plus L4. That is affordable now that the input pipeline is fixed; it was not
affordable at 60 hours per run.

### 4.5 Sequencing

Revised in light of section 2a, which makes two questions urgent that were not before.

1. Get the code into git (section 2, P1) — blocks everything, costs nothing.
2. **Repeat the existing pilot arms at full scale** on the 973-complex test set, with at
   least three seeds. The ordering surface > atomic > ESM and the absence of a transfer
   effect are the two results that decide what this project claims, and both currently
   rest on 48 complexes and one seed. Nothing else is worth doing until this is settled.
3. **Add the fine-tuned transfer arm.** Every atomic result so far froze the encoder. If
   frozen transfer is flat but fine-tuned transfer is not, the conclusion changes
   completely, and this is cheap to test.
4. WALLE implementation and retraining — the headline published comparison, and the
   longest lead time, so start it in parallel with 2.
5. The ablation ladder L1, L2, L4, which also tests whether the paper's VQ formulation
   recovers the codebook our version collapsed.
6. Track B split reconstruction.
7. The downsample-ratio check at 0.1 against 0.2.

If step 2 confirms that a random atomic encoder matches the pretrained one at full
scale, the honest framing of this project changes: the contribution becomes the
atoms-to-surface pretext task and a careful negative result about its transfer, not a
performance claim. That is a publishable outcome and the report should be prepared to
make it, but only on the strength of the full-scale numbers.

Steps 2 and 3 are independent and should run in parallel. Note the `main` QOS caps this
account at 8 CPUs, 2 GPUs and 48 GB in total, so at most two of these jobs run at once
and the pretraining ladder serialises behind them.

## 5. Open questions

- Does the 15% RSA filter change our ranking, or only the absolute numbers? Reporting
  both answers it and is nearly free.
- Is `downsample_ratio = 0.2` hurting? The paper tested 0.01–0.1. One L3 rerun at 0.1
  settles it and also halves patch count, which speeds everything downstream.
- Should the transfer be frozen or fine-tuned? Report both; frozen is the cleaner
  measurement of representation quality, fine-tuned is the stronger number.
- SurfBind predicts at point level and maps to residues by nearest neighbour; we predict
  at residue level directly. This favours neither obviously, but it should be stated in
  the report as a protocol difference rather than left implicit.
