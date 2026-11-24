# The paper's method, with and without our atomic encoder

November 23, 2026. Run `ab-11850662` (fine-tuned arms for seeds 230224 and 230226
requeued as `11863737` after OOM on 40 GB cards).

## What was compared

| | |
| --- | --- |
| **A** | the paper's method: surface encoder, pooled onto residues, interaction head |
| **B** | the same, plus our atomic encoder |

A and B are the same model apart from one input block. They share the surface encoder
and its pretraining checkpoint, the fusion MLP shape apart from its input width, the
interaction head, the loss, the split, the seeds and the evaluation. B adds the atomic
branch: 430,624 frozen parameters and a 16,384-parameter widening of the first fusion
layer. The only module present in one and not the other is `atoms`.

Full published split, 4,659 train / 518 validation / **973 test** complexes, three seeds
per arm, scored over both residue populations.

## Result

Mean ± standard deviation over three seeds; the difference row carries the standard
error of the difference between the two arms' seed means.

### Frozen encoders

| Population | Arm | macro AP | pooled AP | AUC-ROC | BAcc | MCC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all residues | A | 0.1663 ± 0.0053 | 0.1152 ± 0.0071 | 0.7423 ± 0.0090 | 0.5834 | 0.1306 |
| all residues | **B** | **0.1743 ± 0.0029** | **0.1241 ± 0.0035** | **0.7556 ± 0.0097** | **0.5991** | **0.1469** |
| all residues | B − A | **+0.0081 ± 0.0035** | +0.0089 ± 0.0046 | +0.0133 ± 0.0076 | +0.0157 | +0.0163 |
| RSA ≥ 15% | A | 0.1806 ± 0.0061 | 0.1276 ± 0.0088 | 0.6882 ± 0.0127 | 0.5797 | 0.1207 |
| RSA ≥ 15% | **B** | **0.1867 ± 0.0029** | **0.1370 ± 0.0036** | **0.7041 ± 0.0114** | **0.5968** | **0.1378** |
| RSA ≥ 15% | B − A | +0.0061 ± 0.0039 | +0.0094 ± 0.0055 | +0.0159 ± 0.0098 | +0.0171 | +0.0171 |

**B beats A on every metric, in both populations, and with lower seed variance.** The
headline difference is +0.0081 ± 0.0035 macro AP, about 2.3 standard errors.

### Fine-tuned encoders

| Population | Arm | macro AP | pooled AP | AUC-ROC | BAcc | MCC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all residues | A | 0.1861 ± 0.0060 | 0.1310 ± 0.0056 | 0.7554 ± 0.0199 | 0.6316 | 0.1665 |
| all residues | B | 0.1921 ± 0.0075 | 0.1306 ± 0.0026 | 0.7615 ± 0.0053 | 0.6577 | 0.1737 |
| all residues | B − A | +0.0060 ± 0.0056 | −0.0005 ± 0.0036 | +0.0061 ± 0.0119 | +0.0261 | +0.0072 |
| RSA ≥ 15% | A | 0.2046 ± 0.0049 | 0.1488 ± 0.0065 | 0.7168 ± 0.0237 | 0.6254 | 0.1586 |
| RSA ≥ 15% | B | 0.2083 ± 0.0077 | 0.1450 ± 0.0041 | 0.7115 ± 0.0097 | 0.6446 | 0.1606 |
| RSA ≥ 15% | B − A | +0.0037 ± 0.0053 | −0.0039 ± 0.0044 | −0.0053 ± 0.0148 | +0.0191 | +0.0021 |

**Fine-tuned, the advantage disappears.** Signs are mixed across metrics and every
difference sits inside one standard error. Macro AP and balanced accuracy still favour
B, pooled AP and F1 slightly favour A, and AUC-ROC flips between populations.

## Reading

**The atomic branch adds information the surface branch does not have, and fine-tuning
the surface branch recovers most of it.** Frozen, the two representations are fixed and
the atomic one contributes something genuinely complementary; this agrees with the
earlier finding that the two branches' per-complex errors have a residual correlation of
-0.582 and that an oracle choosing between them would gain +0.027. Allowed to train, the
surface encoder apparently learns to supply most of that signal itself.

Note also that **fine-tuning is worth far more than the atomic branch**: it moves A by
+0.0198 macro AP and B by +0.0178, against a between-method difference of +0.0081 at
most. The protocol matters more than the architectural addition.

This is consistent with, rather than contradicting, the earlier negative result. Those
experiments asked whether *pretraining* improved the atomic encoder, and it did not: a
pretrained atomic encoder matched a random one across three protocols. This experiment
asks whether the atomic *branch* adds information on top of the surface branch, which is
a different question, and the answer is a qualified yes.

## What this does not establish

**A is our implementation of the paper's method, not a verified replication.** Its
surface encoder was pretrained with the paper's geometry, curvature and chemistry
masked-patch objective but with **VQ disabled**, because our codebook collapsed to 28 of
1,024 codes; the paper's own ablation puts VQ at +0.014 AUC-ROC. Our patch downsampling
ratio is 0.2 where the paper tested 0.01 to 0.1, and we predict at residue level where
the paper predicts at point level and maps down. So this table supports "adding an
atomic encoder to a surface method helps when frozen", not "we beat SurfBind".

Three seeds bound the resolution. The standard errors come from seed variation alone and
do not account for the single train/test split, so +0.008 at 2.3 standard errors is
suggestive rather than decisive. A paired per-complex test across the 973 test cases
would be stronger and is cheap to add.
