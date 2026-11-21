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
| `11813240` | `runs/nocontext-<id>` | as `11807855` plus `mask_before_context=True` | queued |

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

Depends on `11813385` and refuses to start against an incomplete cache.

| Arm | Tests |
| --- | --- |
| `fusion-pretrained` | both branches transferred from `no-code-11807855` |
| `fusion-random` | the same architecture with no transfer |

The learned gate is itself a result: it is one number per residue saying how much the
model trusts atoms over surface, and it starts at exactly 0.5.

## Supporting jobs

| Job | What | Notes |
| --- | --- | --- |
| `11813385` | partner surfaces for all 12,300 distinct graphs | 8 shards on `main-cpu`, ~21 s each, ~9 h |

The surface cache is keyed by graph SHA-256, shared across splits, idempotent and
resumable, so a shard that hits its time limit can simply be resubmitted.

## Results

Not yet filled in. The first arms of `11813106` were still training when this was
written. Regenerate with:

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
