# Experiment registry

November 21, 2026. Every run launched for the SurfBind comparison, what it tests, and
where its output lands. Results are filled in as arms finish; use
`scripts/benchmark/collect_results.py` to regenerate the tables.

All jobs run on the `main` partition, whose QOS caps this account at **8 CPUs, 2 GPUs
and 48 GB in total**, so at most two GPU arms run at once and everything else queues.
Surface preparation is CPU-only and runs under the separate `main-cpu` QOS, so it does
not consume the GPU allowance.

## Source snapshots

Jobs read their code from a frozen snapshot, never from a live checkout, because an
array task reads its source when it launches and editing underneath a running array
would change the experiment halfway through.

| Snapshot | Revision | Used by |
| --- | --- | --- |
| `fullscale-20261121` | the integrated branch as of launch | `11813106` |
| `improve-20261121` | `docs/surfbind-comparison-plan` HEAD | `11813240`, `11813385`, `11813444`, `11813494` |

## Pretraining runs

| Job | Run directory | Objective | Status |
| --- | --- | --- | --- |
| `11710024` | `runs/full-11710024` | original: contrastive + reconstruction + VQ + code | complete, codebook collapsed to 28/1024 |
| `11807855` | `runs/no-code-11807855` | code and VQ losses weighted zero | complete, 8 h 23 m, 87.7% GPU busy |
| `11813240` | - | as `11807855` plus `mask_before_context=True` | **failed**: CUDA OOM at 10 h |
| `11829675` | `runs/nocontext-<id>` | the same, after sharing the patch distance bias | running |

`11813240` is **F3**. It tests whether hiding masked patches from the surface
transformer makes the atomic encoder carry the reconstruction, which the November 19
diagnostics showed it currently does not: zeroing the atomic features *lowered* the
total loss by 2.4%.

## Supervised arms

Every supervised arm uses the full published split — **4,659 train / 518 validation /
973 test** — at width 128, batch 8, 6 epochs, patience 3, three seeds (230224/5/6), and
a frozen encoder unless stated. Those settings are identical across arrays so the final
table is internally comparable.

### `11813106` — does the current pretraining transfer?

| Arm | Tests |
| --- | --- |
| `esm-only` | sequence-only lower bound |
| `atomic-random` | the control that decides the transfer claim |
| `atomic-nocode-frozen` | transfer from `no-code-11807855` |
| `atomic-nocode-tuned` | the same, fine-tuned rather than frozen |

The fine-tuned arm matters because every atomic result so far froze the encoder. It
shares the from-scratch learning rate, so if it underperforms, a lower encoder learning
rate is the first thing to try before concluding anything.

### `11813444` — F1, exposure-biased attention pooling

| Arm | Tests |
| --- | --- |
| `attn-nocode-frozen` | pooling rule, against `atomic-nocode-frozen` above |
| `attn-random` | that any gain is the rule, not 129 extra parameters |

### `11813494` — F2, gated atomic + surface fusion

Depends on the surface cache and refuses to start against an incomplete one. The first
attempt, `11813494`, did exactly that: all six tasks exited within two seconds because
six surface shards had timed out, which is the guard working rather than a failure.
Resubmitted as `11829676` behind `11829674`.

| Arm | Tests |
| --- | --- |
| `fusion-pretrained` | both branches transferred from `no-code-11807855` |
| `fusion-random` | the same architecture with no transfer |

The learned gate is itself a result: it is one number per residue saying how much the
model trusts atoms over surface, and it starts at exactly 0.5.

## Supporting jobs

| Job | What | Notes |
| --- | --- | --- |
| `11813385` | partner surfaces for all 12,300 distinct graphs | 2 shards finished, 6 hit the 11 h limit at 7,669 built |
| `11829674` | the remaining 4,631 surfaces | resumes; the cache skips what exists |
| `11829689` | the missing fine-tuned random control | 3 seeds |

The surface cache is keyed by graph SHA-256, shared across splits, idempotent and
resumable, so a shard that hits its time limit can simply be resubmitted.

## Results

Full published split, **973 test complexes**, three seeds per arm, mean ± standard
deviation across seeds. Frozen encoder unless the arm says otherwise.

| Arm | Macro AP | Pooled AP | F1 | MCC |
| --- | ---: | ---: | ---: | ---: |
| `atomic-nocode-tuned` (fine-tuned) | **0.1795 ± 0.0059** | 0.1256 | 0.1979 | 0.1583 |
| `atomic-random` | 0.1729 ± 0.0088 | 0.1193 | 0.1883 | 0.1545 |
| `attn-random` (F1) | 0.1721 ± 0.0034 | 0.1163 | 0.1916 | 0.1574 |
| `attn-nocode-frozen` (F1) | 0.1718 ± 0.0014 | 0.1205 | 0.1859 | 0.1560 |
| `atomic-nocode-frozen` | 0.1697 ± 0.0053 | 0.1177 | 0.1879 | 0.1466 |
| `esm-only` | 0.1573 ± 0.0033 | 0.0995 | 0.1651 | 0.1238 |

**Frozen transfer does not work.** The pretrained encoder scores 0.1697 against 0.1729
for a random encoder of the same architecture: **0.0032 worse**, well inside a
seed-to-seed spread of 0.005 to 0.009. At 973 complexes and three seeds this is far
better powered than the 48-complex pilot, and it agrees with everything else measured —
the linear probes could not separate pretrained from random features, and the decoder
interventions showed the pretext task does not need the atomic encoder at all.

**Exposure-biased attention pooling does not help.** It moves the pretrained arm by
+0.0021 and the random arm by -0.0008. Both are noise. Hypothesis M1 is not supported:
the unweighted mean was not what was holding the atomic branch back.

**Fine-tuning is the only thing that moves.** `atomic-nocode-tuned` is +0.0066 over the
frozen random control, roughly one standard error. But that arm differs from its
comparator in *two* ways, the initialisation and whether the encoder trains at all, so
job `11829689` adds the missing arm: a random encoder, fine-tuned. Until it lands the
+0.0066 cannot be credited to pretraining.

**Structure beats sequence, robustly.** Every structural arm sits at 0.170 to 0.180
against 0.1573 for ESM alone, a gap of 0.012 to 0.022 that is larger than any difference
among the structural arms.

Note these absolute numbers are well below the 48-complex pilot's 0.25 to 0.29. The
pilot cohort was filtered to human antigens, X-ray structures at 3 A or better, a single
antigen chain and at most 400 residues; the full test split is not.

Regenerate with:

```sh
python scripts/benchmark/collect_results.py \
    "$SCRATCH/Antibody-Antigen-Prediction-Project/runs/fullscale-11813106" \
    "$SCRATCH/Antibody-Antigen-Prediction-Project/runs/pooling-11813444" \
    "$SCRATCH/Antibody-Antigen-Prediction-Project/runs/fusion-11813494"
```

For reference, the 48-complex pilot that motivated all of this gave macro AP of 0.2907
for the authors' pretrained surface blocks, 0.2828 for a randomly initialised surface
model, 0.2658 for our best pretrained atomic model, 0.2547 for a random atomic model and
0.2291 for ESM alone. Pretrained minus random atomic was +0.0111 with a 95% interval of
[-0.0055, +0.0323]. Those numbers rest on 48 complexes and one seed; these arrays are
what replace them.
