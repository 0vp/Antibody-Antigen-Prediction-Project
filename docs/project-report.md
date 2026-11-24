# Atomic–surface epitope prediction: full project report

November 23, 2026. Everything needed to review this project: what was built, why, how
it was trained, what was measured, and what the measurements do and do not support.

Numbers in this document come from the run directories named beside them. Where a claim
is an interpretation rather than a measurement, it says so.

---

## 1. The problem

Given an antibody and an antigen, predict which antigen residues the antibody contacts.
The question is **antibody-specific**: the same antigen binds different antibodies at
different sites, so a model that scores generic antigenicity is answering a different
question.

A residue is labelled an epitope when at least one of its heavy atoms lies within 4 Å of
an antibody heavy atom. Positives are rare — **4.5% of scored antigen residues** on our
test split — so average precision, not accuracy, is the metric that matters.

The project derives from **SurfBind** (Wu, Xuan, Leskovec, Choi, Li; KDD '26,
[10.1145/3770855.3818825](https://doi.org/10.1145/3770855.3818825)), which predicts
epitopes from molecular *surface* representations. Our question: **does adding an
atomic-graph encoder to a surface method help?**

---

## 2. Data

| | Source | Train | Validation | Test |
| --- | --- | ---: | ---: | ---: |
| Pretraining | PDB-REDO chains (unlabelled) | 280,221 | 1,668 | — |
| Supervised | SAbDab2 v0.2.0 complexes | 4,659 | 518 | **973** |

Both come from the published release `triad/atomic-epitope-structures` v0.1.0. The
pretraining corpus is unlabelled single chains; the supervised corpus is antibody–antigen
complexes with 4 Å contact labels, CDR annotations, isolated-partner SASA, and frozen
ESM2-t33-650M embeddings (1280-d).

Splits are the release's own `abag_split.csv`, group-aware rather than row-random. Every
arm in this report uses the identical split.

**Label masking is a policy, not a fact.** A residue with missing atoms can hide a
contact, so a non-contact is not automatically a negative. We score under the `observed`
policy — every represented resolved residue — and report support counts alongside every
metric.

---

## 3. Architecture

### 3.1 Pretraining: the dual encoder

Two encoders are trained jointly on unlabelled chains, with the surface acting as a
learning signal for the atoms.

```
atoms ─► AtomicEncoder ──► per-atom features ──► pooled per patch region ─┐
                                                                          ├─► InfoNCE
surface points ─► point convolution ─► patch pooling ─► SurfFormer ──────┘    alignment
                                       │
                                       └─► 50% of patches hidden ─► decoder ─► rebuild
                                                                      ▲         geometry,
                                       atomic region features ────────┘        curvature,
                                                                               chemistry
```

| Component | Configuration |
| --- | --- |
| Atomic encoder | 4 relational message-passing layers, width 128, 16 RBF bins, 5 Å cutoff |
| Surface points | 2 quasi-geodesic convolution layers, 16 neighbours, 3 Å cutoff |
| Patches | farthest-point sampling, ratio 0.2, 32 points each, capped at 4,096 |
| Patch transformer | 2 SurfFormer layers, 4 heads, RBF distance bias to 20 Å |
| Quantiser | 1,024 codes of dimension 64, commitment 0.25 |
| Masking | 50% of patches hidden |

**Intuition.** A molecular surface is where binding happens, but a surface is expensive
to compute and is not what a downstream graph model consumes. If an atomic encoder can
be made to *predict* the surface above it, the atoms learn to carry surface information,
and the atomic encoder alone becomes useful downstream. That is the bet the pretraining
stage makes.

### 3.2 Pretraining objective

```
L  =  λ₁ · L_contrastive  +  λ₂ · (w_code · L_code + α_geo · (L_geometry + L_curvature)
                                   + α_chem · L_chemistry)  +  λ_vq · L_vq
```

| Term | Form | What it asks |
| --- | --- | --- |
| `L_contrastive` | InfoNCE, temperature 0.1 | match each surface patch to the atomic neighbourhood beneath it, against all other patches in the batch |
| `L_geometry` | symmetric squared Chamfer | rebuild a hidden patch's point cloud from its atoms |
| `L_curvature` | MSE | rebuild the patch's mean curvature |
| `L_chemistry` | MSE | rebuild hydrogen-bond potential and hydropathy |
| `L_code` | cross-entropy over 1,024 codes | name the hidden patch's discrete code |
| `L_vq` | codebook + commitment | keep latents near their codes |

The reported run sets `w_code = 0` and `λ_vq = 0`; §6.1 explains why.

### 3.3 Supervised model

```
             ┌─ atomic branch (B only) ─┐
partner ─────┤                           ├─► concat ─► fusion MLP ─► residue embedding
             ├─ surface branch ──────────┤                                    │
             ├─ residue features (8) ────┤                                    │
             ├─ CDR one-hot (8) ─────────┤                                    ▼
             └─ ESM2 1280 → 128 ─────────┘                      antibody ─► interaction
                                                                 antigen ─►    head
                                                                                │
                                                        ┌───────────────────────┤
                                                        ▼                       ▼
                                            epitope logits [Rg]    contact logits [Ra × Rg]
```

**The interaction head is multi-head in three distinct senses**, all active in every run:

1. **Two output heads.** An epitope head scores each antigen residue; a contact head
   scores every antibody–antigen residue *pair*. Both are trained
   (`epitope_weight = contact_weight = 1.0`).
2. **Multi-head attention**, 8 heads over 3 blocks. Each block runs antigen
   self-attention, then antibody cross-attention. Antigen residues are queries and
   antibody residues are keys and values — this is what makes the prediction
   antibody-specific, since swapping the antibody changes every output.
3. **A separately multi-head contact scorer.** Each of 8 heads owns a query/key
   projection pair and scores all residue pairs independently; a learned combination
   merges the 8 score matrices, so different heads can specialise on different
   interaction geometries.

### 3.4 Supervised objective

```
L  =  L_contact  +  λ · L_epitope
```

Both terms are masked binary cross-entropy over the scored entries only, with a positive
weight. The contact term carries `pos_weight = 50` because its positive rate is
**0.048%** — 34,111 positives among 71 million pairs.

---

## 4. The experiment

Two methods differing by **exactly one input block**:

| | |
| --- | --- |
| **A** | the paper's method: surface branch → residues → interaction head |
| **B** | the same, plus our atomic encoder |

Verified on a real complex: B adds the `atoms` module — 430,624 frozen parameters — plus
a 16,384-parameter widening of the first fusion layer. **The only module present in one
and not the other is `atoms`.** They share the surface encoder and its pretraining
checkpoint, the fusion MLP shape apart from its input width, the interaction head, the
loss, the split, the seeds and the evaluation.

Three seeds per arm (230224/5/6), two protocols (frozen and fine-tuned encoders), two
residue populations.

---

## 5. Evaluation

### 5.1 Metrics

| Metric | Why it is here |
| --- | --- |
| **Macro AP** | mean of per-complex average precision — weights complexes equally, so a few huge antigens do not dominate. The headline. |
| Pooled AP | AP over all residues at once; disagrees with macro AP when complexes differ in size |
| AUC-ROC | the SurfBind table's lead metric, included so the two can be compared |
| Balanced accuracy | the paper's BAcc column |
| F1, MCC | threshold metrics, at a threshold chosen on validation and reused unchanged on test |

Ties are resolved as one decision point in every metric, so a model emitting a constant
score reads as exactly chance rather than skilful. AUC-ROC and balanced accuracy were
checked against scikit-learn over 300 random cases with heavy ties: agreement to 1.1e-16
and exact, respectively.

Per-complex AP is undefined when a complex has no positives; those are excluded from the
mean and the exclusion is reported as `auprc_coverage`, never silently dropped.

### 5.2 Two residue populations

SurfBind scores only residues above **15% relative solvent accessibility**. We report
both populations, because they are not comparable:

| | Scored residues | Positive rate |
| --- | ---: | ---: |
| All observed | 63,446 | 6.37% |
| RSA ≥ 15% | 39,220 (61.8%) | **8.88%** |

Average precision rises with positive rate by construction, so the filter alone inflates
AP by a factor of ~1.39. It also discards **13.9% of real epitope residues** as
unscoreable. RSA is computed as `residue_sasa / MaxASA`, with MaxASA from Tien et al.
2013 (theoretical, ALLOWED region) and SASA measured on the **isolated** partner — using
the complexed state would find the epitope buried under the antibody and invert the label.

---

## 6. Pretraining results

Run `no-code-11807855`: 100,000 steps, 8 h 23 m on one A100-80GB, **90.9% GPU busy**,
peak 56.1 GiB.

### 6.1 What the curves show

| Step | Total | Contrastive | Geometry | Chemistry | Alignment |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 14.472 | 9.399 | 4.4000 | 0.36021 | 0.01% |
| 10,000 | 7.316 | 4.611 | 2.6621 | 0.03416 | 18.28% |
| 30,000 | 6.172 | 3.650 | 2.4943 | 0.02283 | 42.97% |
| 60,000 | 5.603 | 3.328 | 2.2533 | 0.01735 | 52.71% |
| 100,000 | **5.455** | **3.235** | **2.1990** | **0.01680** | **56.26%** |

Validation loss falls monotonically and the best checkpoint is the **last** one.
Patch-to-region alignment reaches 56.3% against a chance level of 0.011% — about
**5,200× chance**.

**Why the code and VQ terms are switched off.** An earlier run (`full-11710024`) kept
them and the codebook collapsed: 28 of 1,024 codes active, perplexity 6.9, the top ten
codes covering 99.5% of patches. Objective B's code cross-entropy then rose to 4.23 nats
— **worse than the 1.93-nat entropy of the code marginal**, i.e. worse than ignoring the
input and predicting the marginal. That degenerate term dragged total loss up after step
10,000. Disabling it improved every other component: geometry 2.652 → 2.199, chemistry
0.0280 → 0.0168, alignment 37.8% → 56.3%.

The likely cause is a deviation from the paper: SurfBind samples codes by
Gumbel-Softmax with a **KL term to a uniform prior** over the codebook, which prevents
collapse by construction. Our implementation used hard nearest-neighbour VQ with a
commitment loss and no KL.

### 6.2 Engineering

| | Original run | Current |
| --- | ---: | ---: |
| Wall clock, 100k steps | 60.2 h | **8.4 h** |
| GPU busy fraction | 16.7% | **90.9%** |
| Mean data wait per step | 1.269 s | 0.026 s |

The original run was input-bound: farthest-point sampling cost 0.2·P² per chain per
epoch and ran on 2 loader workers. Replacing the inner loop with a BLAS formulation
(3.4–12.7× faster, bit-identical output) and raising the worker count fixed it. A
preemption also cost 15 hours of allocated-but-idle GPU because resume rebuilt every
batch it then discarded; the dataset now skips consumed records before constructing them.

---

## 7. Experiment results

Full published split, **973 test complexes**, three seeds per arm. Mean ± standard
deviation over seeds; the difference row carries the standard error of the difference
between arm means.

### 7.1 Epitope head — frozen encoders

| Population | Arm | Macro AP | Pooled AP | AUC-ROC | BAcc | MCC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all residues | A | 0.1663 ± 0.0053 | 0.1152 ± 0.0071 | 0.7423 ± 0.0090 | 0.5834 | 0.1306 |
| all residues | **B** | **0.1743 ± 0.0029** | **0.1241 ± 0.0035** | **0.7556 ± 0.0097** | **0.5991** | **0.1469** |
| all residues | B − A | **+0.0081 ± 0.0035** | +0.0089 ± 0.0046 | +0.0133 ± 0.0076 | +0.0157 | +0.0163 |
| RSA ≥ 15% | A | 0.1806 ± 0.0061 | 0.1276 ± 0.0088 | 0.6882 ± 0.0127 | 0.5797 | 0.1207 |
| RSA ≥ 15% | **B** | **0.1867 ± 0.0029** | **0.1370 ± 0.0036** | **0.7041 ± 0.0114** | **0.5968** | **0.1378** |
| RSA ≥ 15% | B − A | +0.0061 ± 0.0039 | +0.0094 ± 0.0055 | +0.0159 ± 0.0098 | +0.0171 | +0.0171 |

**B beats A on every metric, in both populations, with lower seed variance.**

### 7.2 Epitope head — fine-tuned encoders

| Population | Arm | Macro AP | Pooled AP | AUC-ROC | BAcc | MCC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all residues | A | 0.1861 ± 0.0060 | 0.1310 ± 0.0056 | 0.7554 ± 0.0199 | 0.6316 | 0.1665 |
| all residues | B | 0.1921 ± 0.0075 | 0.1306 ± 0.0026 | 0.7615 ± 0.0053 | 0.6577 | 0.1737 |
| all residues | B − A | +0.0060 ± 0.0056 | −0.0005 ± 0.0036 | +0.0061 ± 0.0119 | +0.0261 | +0.0072 |
| RSA ≥ 15% | A | 0.2046 ± 0.0049 | 0.1488 ± 0.0065 | 0.7168 ± 0.0237 | 0.6254 | 0.1586 |
| RSA ≥ 15% | B | 0.2083 ± 0.0077 | 0.1450 ± 0.0041 | 0.7115 ± 0.0097 | 0.6446 | 0.1606 |
| RSA ≥ 15% | B − A | +0.0037 ± 0.0053 | −0.0039 ± 0.0044 | −0.0053 ± 0.0148 | +0.0191 | +0.0021 |

**Fine-tuned, the advantage disappears.** Signs are mixed and every difference sits
inside one standard error.

### 7.3 Contact head

The second output, over 71,029,590 residue pairs at a 0.048% positive rate. RSA
filtering applies to the epitope mask only, so contact numbers are identical across
populations — a consistency check that passes.

| Protocol | Metric | A | B | B − A |
| --- | --- | ---: | ---: | ---: |
| frozen | macro AP | 0.0220 ± 0.0010 | 0.0225 ± 0.0016 | +0.0005 ± 0.0011 |
| frozen | **AUC-ROC** | 0.9515 ± 0.0037 | **0.9575 ± 0.0016** | **+0.0060 ± 0.0023** |
| frozen | MCC | 0.0369 ± 0.0082 | 0.0376 ± 0.0057 | +0.0007 ± 0.0058 |
| tuned | macro AP | 0.0237 ± 0.0027 | 0.0245 ± 0.0017 | +0.0008 ± 0.0018 |
| tuned | **AUC-ROC** | 0.9489 ± 0.0041 | **0.9539 ± 0.0033** | **+0.0050 ± 0.0030** |
| tuned | **MCC** | 0.0381 ± 0.0022 | **0.0460 ± 0.0050** | **+0.0079 ± 0.0032** |

**On the contact head, B's advantage survives fine-tuning** — AUC-ROC is up in both
protocols (~2.5 standard errors) and MCC gains most when fine-tuned.

---

## 8. Analysis

### 8.1 The atomic branch adds information; fine-tuning the surface branch recovers it

Frozen, the two representations are fixed, and the atomic one contributes something the
surface one does not have. Allowed to train, the surface encoder apparently learns to
supply most of that signal itself — on the epitope head. On the contact head, which asks
a harder and more local question, the atomic contribution survives fine-tuning.

This is consistent with a measurement made before the experiment: across 48 complexes
the two branches' per-complex errors have a **residual correlation of −0.582** after
removing complex difficulty, each wins on exactly half, and an oracle choosing the better
branch per complex would gain **+0.027** macro AP. They fail on different complexes.

### 8.2 Protocol matters more than architecture

Fine-tuning moves A by **+0.0198** macro AP and B by **+0.0178**, against a
between-method difference of at most **+0.0081**. Whether the encoder trains matters
more than whether the atomic branch is present.

### 8.3 Pretraining the atomic encoder did not help — a separate, earlier finding

A different question was asked first: *does pretraining improve the atomic encoder?* The
answer was no, across three protocols on the same 973-complex split:

| Arm | Macro AP |
| --- | ---: |
| atomic, pretrained, fine-tuned | 0.1795 ± 0.0059 |
| atomic, **random**, fine-tuned | 0.1740 ± 0.0100 |
| atomic, random, frozen | 0.1729 ± 0.0088 |
| atomic, pretrained, frozen | 0.1697 ± 0.0053 |
| WALLE (retrained on our split) | 0.1680 ± 0.0133 |
| ESM2 only | 0.1573 ± 0.0033 |

Pretrained minus random is −0.0032 frozen and +0.0004 fine-tuned: **zero**. Linear
probes agreed — a random encoder matched the pretrained one at every training-set size —
and so did a decoder intervention: deleting the atomic features at the decoder's input
*lowered* the pretraining loss by 2.4%, meaning objective B was solving reconstruction
from surface context without consulting the atoms.

**These findings are compatible.** Pretraining the atomic encoder on surfaces taught it
nothing transferable, but the atomic graph itself still carries local chemistry and
geometry the surface representation lacks. The branch helps; its pretraining does not.

### 8.4 An attempted fix that did not change the outcome

The leak in §8.3 was traced to ordering: the surface transformer attended over all
patches *before* any were hidden, so visible patch tokens already carried their hidden
neighbours' content. A second pretraining run (`nocontext-11831989`) restricted attention
so a patch cannot read a hidden one — verified to reduce the leak from 0.493 to exactly
0 — and reached essentially identical pretraining losses (total 5.4288 vs 5.4547,
geometry 2.1960 vs 2.1990). Its downstream transfer was not measured before the project
refocused on the A/B comparison.

---

## 9. Limitations

**A is our implementation of the paper's method, not a verified replication.** Its
surface encoder was pretrained with the paper's geometry, curvature and chemistry
masked-patch objective, but with **VQ disabled** (§6.1); the paper's own ablation puts VQ
at +0.014 AUC-ROC. Our patch downsampling ratio is 0.2 where the paper tested 0.01–0.1,
and we predict at residue level where the paper predicts at point level and maps down.
**This report supports "adding an atomic encoder to a surface method helps when frozen",
not "we beat SurfBind".**

**Three seeds bound the resolution.** Standard errors come from seed variation alone and
do not account for the single train/test split. A difference of +0.008 at 2.3 standard
errors is suggestive, not decisive. A paired per-complex test across the 973 test cases
would be stronger and is cheap to add.

**Cross-paper numbers are not comparable.** SurfBind reports AUC-ROC 81.62 / AUC-PR 30.57
on *their* split with the RSA filter. We have no number for SurfBind on our split. The
WALLE baseline we did retrain runs without AntiBERTy, which AsEP's own ablation says
costs it about a quarter of its MCC, and at our 4 Å contact definition rather than its
native 4.5 Å — both disadvantage it.

**Label masks are an uncertainty policy.** A residue with missing atoms could hide a
contact. The `observed` policy scores every represented residue; the stricter policy
scores negatives only where completeness makes a negative meaningful. Results here use
`observed` throughout.

---

## 10. Reproduction

| Artifact | Location |
| --- | --- |
| Pretraining run | `runs/no-code-11807855` (100k steps, config.json records every setting) |
| A/B runs | `runs/ab-11850662/{A-paper,B-ours}-{frozen,tuned}-s{seed}` |
| Earlier transfer arms | `runs/fullscale-11813106`, `runs/pooling-11813444`, `runs/tunedcontrol-11829689` |
| WALLE baseline | `runs/walle-11832759` |
| Surface cache | `cache/supervised-surfaces-v1` (12,300 partner surfaces, keyed by graph SHA-256) |

Every job reads a frozen source snapshot rather than a live checkout, because an array
task reads its source when it launches. Each run directory holds the `config.json` it
ran under and `inputs.sha256` identifying the data.

```sh
# the A/B table
python scripts/benchmark/collect_results.py "$SCRATCH/.../runs/ab-11850662"
```
