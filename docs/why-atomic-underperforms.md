# Why the atomic branch underperforms, and the cheapest ways to fix it

November 21, 2026. Companion to `surfbind-comparison-plan.md`. Everything numbered
below is measured, on the 48-complex pilot cohort unless stated; the conclusions are
hypotheses with supporting evidence, not settled results.

The thing to explain:

| Model | Macro AP |
| --- | ---: |
| Surface, pretrained attention | 0.2907 |
| Surface, **random initialisation** | 0.2828 |
| Atomic, 100k pretrained, code losses off | 0.2658 |
| Atomic, random initialisation | 0.2547 |
| ESM only | 0.2291 |

A randomly initialised surface model beats our pretrained atomic model by 0.017. An
untrained representation beating a trained one says the problem is **where the
representation lives**, not how long it trained.

## M1 — Mean-pooling over atoms dilutes the residues we are asked about

`AtomicEncoder.pool_residues` takes an unweighted mean over every atom in a residue.
An epitope label asks whether an antibody heavy atom comes within 4 Å of *any* heavy
atom of this residue, which only solvent-exposed atoms can do.

Measured over 13,748 antigen residues in 60 test complexes, using the release's
`atom_sasa`:

- a residue's heavy atoms are **51.7% exposed on average** (median 0.571)
- **39.8% of residues have under half their atoms exposed**
- 9.2% of residues are fully buried

So the mean mixes contactable and non-contactable atoms at roughly one to one, and for
two residues in five the buried atoms dominate the vector the head sees. The surface
branch never has this problem: it represents the solvent-accessible boundary and nothing
else. This is the most likely reason an untrained surface model outscores a trained
atomic one.

## M2 — The pretext task does not require the atomic encoder

From the November 19 decoder-input diagnostics on the full 1,668-chain validation split,
paired on identical batches and masks:

| Intervention | Total | Code | Geometry | Chemistry |
| --- | ---: | ---: | ---: | ---: |
| Zero the atomic region features | **-2.4%** | **-9.9%** | +4.1% | +269% |
| Shift atomic features within the chain | +1.1% | -0.3% | +3.1% | +130% |

**Deleting the atomic features makes the total loss go down.** Only chemistry genuinely
depends on them. The cause is ordering: in `model.py` the surface encoder runs its
global self-attention over *all* patches, and masking is applied afterwards. Visible
patch tokens therefore already carry hidden-patch information, through both patch
overlap and attention, so the decoder can rebuild a hidden patch from its neighbours
without consulting the atoms beneath it.

If the pretext task can be solved without the atomic encoder, the atomic encoder does
not learn to carry surface information, and there is nothing for transfer to move. That
matches every downstream measurement: pretrained minus random atomic is +0.0111 with a
95% interval of [-0.0055, +0.0323], and linear probes could not separate the pretrained
encoder from a random one at any training-set size.

## M3 — The two branches are complementary, and we only ever use one

This is the most actionable finding. Per-complex average precision, atomic against
surface:

- atomic wins on **24 of 48** complexes, surface on the other 24
- mean absolute per-complex difference **0.0716**, four times the 0.0170 aggregate gap
- after removing the shared "this complex is hard" component, their residual
  correlation is **r = -0.582**

They are not two attempts at the same function. They fail on different complexes, and
anti-correlatedly so. What that is worth:

| Combination | Macro AP | vs best single arm |
| --- | ---: | ---: |
| Best single arm (surface) | 0.2828 | — |
| Oracle per-complex pick of atomic or surface | **0.3101** | **+0.0273** |
| Oracle over atomic, surface, surface-pretrained | 0.3271 | +0.0443 |
| Naive 50/50 score average | 0.2743 | **-0.0085** |

The oracle headroom is larger than the entire gap to the paper's surface model, and
about twice the pretraining effect SurfBind reports. The last row is the important
warning: **averaging the two makes things worse.** Any fusion has to be selective.

## M4 — Every atomic arm so far froze the encoder

All atomic numbers above use `--freeze-encoder`. Fine-tuned transfer is usually the
stronger protocol and has never been run. Array `11813106` now includes it.

## What to do, cheapest first

### F1 — Attention pooling over atoms, biased by exposure

Targets M1, which has the best evidence and the smallest fix. Replace the unweighted
mean in `pool_residues` with a single-query attention pool:

```
w_i = softmax_i( q · h_i + beta * sasa_i )      h_residue = sum_i w_i h_i
```

One learned query vector, one scalar `beta`, roughly 130 parameters. It lets a residue's
exposed atoms speak for it instead of being averaged against its buried ones. SASA is
already in the supervised featuriser with an explicit presence flag, and when it is
absent (PDB-REDO pretraining graphs) `beta * sasa` drops out and this degrades to plain
attention pooling, so the same code serves both stages.

### F2 — Gated fusion of the atomic and surface branches

Targets M3, and is the suggestion from the request. Run both encoders and let a
per-residue gate choose:

```
alpha_k = sigmoid( w · [ h_atom_k ; h_surf_k ; exposure_k ] )
h_k     = alpha_k * h_atom_k + (1 - alpha_k) * h_surf_k
```

About 2k parameters. Measured headroom +0.027 macro AP, and the physical prior is
clean: buried and near-surface chemistry is what the atomic graph knows, the shape of
the accessible boundary is what the surface knows.

**One honest caveat.** Whether a gate can *realise* the oracle is not established. I
checked whether the winning branch is consistent within an antigen group and only 4 of
the 9 multi-complex groups were sign-consistent, which is close to chance. That test is
weak — 48 complexes, 26 groups — and it measures complex-level predictability, whereas a
per-residue gate has 8,134 residues of signal and a physical feature to key on. But the
oracle is an upper bound, and a learned gate will capture some fraction of it, not all.

Build F1 first: it is smaller, and a better atomic readout raises the ceiling F2 is
trying to reach.

### F3 — Mask before the surface encoder contextualises

Targets M2, and is the only fix here that repairs the pretraining itself rather than
working around it. Apply the patch mask *before* the surface encoder's global attention
instead of after, so the sole route from a hidden patch to the decoder runs through the
atoms beneath it. That is a reordering in `DualEncoderPretrainer.forward`, plus honest
handling of patch overlap: points shared between a hidden and a visible patch should be
dropped from the visible one, or the leak persists in a smaller form.

This needs a fresh pretraining run to evaluate, which now costs about 8 GPU-hours rather
than 60. The diagnostic that tells you it worked is the one in M2 run again: zeroing the
atomic region features should make the loss go **up**, substantially, on geometry as
well as chemistry.

### F4 — Fine-tuned transfer

Running now as part of array `11813106`. Note that it uses the same learning rate as the
from-scratch arms, so if it underperforms, a lower encoder learning rate is the first
thing to try before concluding anything.

## What this does not say

The pilot numbers are 48 complexes and one seed, and every interval spans or nearly
spans zero. M1 and M3 rest on measurements that do not depend on that cohort — the
exposure statistics come from 13,748 residues, and the decoder interventions from the
full 1,668-chain validation split — but the macro AP ordering that motivates them does.
Array `11813106` re-runs the atomic arms on all 973 test complexes with three seeds. The
surface arms cannot join it until surface features are generated beyond the 153 pilot
complexes, which is the one piece of infrastructure still missing for the comparison the
report needs.
