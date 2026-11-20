# Pretraining operations

## Prepared on November 14, 2026

Base revision is 5e1dcb6 on Pretrain. Surface preprocessing has published 280,221 training chains and all 1,668 validation chains. One training chain was excluded. The run reads only the PDB-REDO component.

New runs export the mean-pooled trained atomic features directly. Legacy exports retain their original Linear + LayerNorm behavior when their saved configuration lacks export_projection. Training resume requires the new checkpoint contract. Older training states need a separate migration decision and are rejected explicitly.

## Run artifacts

Each run owns its directory under $SCRATCH/Antibody-Antigen-Prediction-Project/runs/.

- metrics.jsonl contains timestamped training and validation measurements.
- monitor.html renders the loss and diagnostic curves without external services or dependencies.
- state.pt stores the full optimizer, scaler, mask RNG and replay state. It is published by atomic replacement after fsync.
- model.pt contains the latest exported atomic weights.
- best-model.pt contains the export with the lowest observed validation total loss. Use it with this run's config.json. It is a diagnostic selection, since the learned code targets can move during training.
- config.json and inputs.sha256 identify the configuration and data. state.pt is authoritative if interruption occurs between checkpoint and sidecar writes.
- failure.json records a caught training exception. An externally killed process may leave the previous status, so always check Slurm as well.

Resume verifies configuration, surface configuration, source digest, train and validation artifact digests, and worker count before loading. Masks stay on a CPU generator even during CUDA training. Metrics newer than the durable state are removed before replay. Nonfinite gradients and skipped data raise errors. An epoch producing no full training batch fails promptly.

## Monitoring

From the project root, using its Python environment:

```sh
python scripts/pretrain/monitor_pretrain.py --run /absolute/path/to/run
```

Open the generated monitor.html. It is a snapshot and must be regenerated for fresh data. The pilot refreshes it every ten seconds. JSONL is the durable source for all curves. Slurm is the authority for queued/running/completed state.

The plots show total, contrastive, reconstruction, geometry, curvature, chemistry, code classification and VQ losses; alignment accuracy and its 1/M chance level; the log(M) contrastive chance loss; codebook perplexity; gradient norm; learning rate; optimizer-step throughput; and peak allocated GPU memory. Throughput excludes input loading and validation, so use job wall time for end-to-end cost.

Validation runs before the first update. It uses the same deterministic shard order and masks each time, includes partial batches, and records the number of batches evaluated. These are equal-weight batch means over a capped validation sample. A final full-split evaluation is required before reporting generalization.

## Pilot and convergence decisions

Pilot 11706389 is bounded to 200 optimizer steps on one 80 GB A100, with batch size eight, BF16 training, two loader workers, twenty warmup steps, logging every ten steps, and validation every fifty steps over four batches. It runs from an isolated source snapshot at:

$SCRATCH/Antibody-Antigen-Prediction-Project/preparation-20261114

The controller deliberately sends SIGTERM after at least thirty logged steps, checks the interrupted checkpoint, then resumes the same run through the normal CLI. CUDA tests verify exact parameter and mask-state restoration, then compare the next full-precision optimizer update. BF16 GPU reductions can vary slightly between evaluations; the real CLI restart pilot uses BF16. The first BF16 equality test was too strict and stopped job 11706368 before training; both corrected CUDA checks passed in job 11706379.

The pilot can establish execution and restart correctness. It cannot establish convergence. After it passes, run a longer pilot spanning at least several validation points beyond warmup before selecting the full training budget. Compare held-out geometry, curvature and chemistry to step zero, and alignment to chance. Inspect whether the total loss falls mainly through VQ while physical reconstruction remains flat. Perplexity close to one for repeated evaluations is a collapse signal. Persistently nonfinite values, failed reads or restart errors block continuation.

The current objective retains its previous chemistry weighting, VQ initialization and masking order so this pilot measures the engineering changes without silently changing those experiments. Visible surface features can carry hidden-patch information through overlap and attention. Loss improvement does not by itself establish useful atomic transfer. Resolve the masking experiment and assess codebook usage before investing in a full run.

## Production launch

The existing train_job.sh accepts additional CLI arguments, explicit RESUME=1, and VALIDATE_EVERY / VALIDATION_BATCHES overrides. Defaults are validation every 500 steps over 32 batches. The production job still requests one A100 80 GB and uses the full configured schedule. A fresh run must use a new run directory. Preserve its source snapshot and worker count for reproducible replay.

No full 100,000-step run was submitted during preparation. The supplied supervised code is not involved in this stage.

## Pilot retries

Job 11706379 passed both CUDA checks and reached step 20, then failed in console printing with OSError 121 (Remote I/O error). Its failure.json and metrics are retained. Job 11706389 retries the identical model and schedule on another GPU node, with Slurm output at ~/pretrain-logs/pretrain-pilot-11706389.out. Its run directory is runs/pilot-11706389.

## Verified pilot result

Job 11706389 completed 200 steps in 9 minutes 22 seconds, exit 0. SIGTERM checkpointed at step 35 and the same CLI resumed successfully. Validation used four deterministic batches. Total loss declined from 46.5003 to 18.2443; geometry 4.4070 to 2.8283; curvature 0.3204 to 0.0200; chemistry 0.3707 to 0.1080. Codebook perplexity was 153.6 at step 200. Alignment equaled its chance level, and contrastive loss 9.2085 was close to log(M)=9.2099. This verifies restart and early reconstruction learning, while alignment learning remains unresolved.

Job 11706469 is a separate 4,000-step convergence pilot with 500 warmup steps, sixteen validation batches every 250 steps, and logging every fifty steps. It uses the same isolated source snapshot, batch size eight and two workers. Its live dashboard is runs/convergence-11706469/monitor.html. Its Slurm log is ~/pretrain-logs/pretrain-convergence-11706469.out. The controller refreshes the dashboard every thirty seconds. It has a four-hour limit.

The 200-step run has a completed cosine schedule and is retained as engineering evidence. The longer pilot starts a new schedule and initialization. Review its held-out physical targets and alignment against chance before authorizing a full training budget.

## Full validation audit, November 14, 2026

Convergence job 11706469 completed 4,000 steps in 2:00:55. Evaluation job 11708896 completed in 9:38, exit 0, and checked all 1,668 validation chains exactly once across 210 batches. It compared the final full checkpoint with the same seeded initialization, using float32 evaluation, two loader workers, identical masks, and equal-weight batch means including partial worker batches. These full-split numbers supersede the sixteen-batch monitoring numbers for reporting this checkpoint.

| Metric | Initial | Step 4,000 |
| --- | ---: | ---: |
| Total loss | 46.6633 | 10.3204 |
| Contrastive loss | 9.4142 | 7.2804 |
| Geometry loss | 4.4156 | 2.7391 |
| Curvature loss | 0.32049 | 0.00901 |
| Chemistry loss | 0.37002 | 0.04467 |
| Patch-to-region top-1 accuracy | 0.0114% | 0.5907% |

The full-split chance accuracy is 0.01063%, so final alignment is 55.6 times chance. Absolute retrieval accuracy remains low. Total loss includes learned code targets and is not sufficient evidence of transferable atomic features.

The trained codebook assigned at least one patch to 115 of 1,024 codes. Global assignment perplexity was 73.79; the mean per-batch perplexity was 57.15. These are different statistics. The most frequent code covered 7.08% of patches, and the ten most frequent covered 30.78%. This establishes substantial unused capacity, not single-code collapse; inactive counts refer only to this validation split.

Paired decoder-input interventions used the first sixteen validation batches and identical masks. The normal decoder scored geometry 2.74140, chemistry 0.04567, and code cross-entropy 0.12600. Zeroing atomic region features increased geometry loss by 1.38% and chemistry loss by 147.25%, while code loss changed by -0.48%. Cyclically shifting atomic region features within each chain increased geometry by 1.16%, chemistry by 67.07%, and code loss by 0.10%. Zeroing visible surface embeddings increased code loss by 243.36%. Atom and surface encoders, code targets, and contrastive inputs remained unchanged. These are input interventions on a fixed model, not retrained ablations; small top-1 differences between repeated passes can arise from GPU reduction/tie sensitivity.

Interpretation: full-split reconstruction and alignment improvements are real under this protocol. Chemistry reconstruction depends on local atomic features, while geometry and code prediction have weak sensitivity to the tested atomic interventions. The model encodes surfaces before masking, so visible embeddings may already contain masked-patch information. The interventions support investigating surface dependence but do not prove the specific leakage mechanism. The cosine schedule also reaches nearly zero learning rate at step 4,000, so the final plateau does not establish model capacity saturation.

Next decision: retain this checkpoint as the baseline. Before a long run, perform a controlled comparison that removes hidden-patch information before surface contextual encoding, accounting for overlapping patches, and measures externally defined reconstruction targets. Inspect codebook initialization and assignment coverage separately. No longer training run or supervised pipeline was launched as part of this audit.

Artifacts on Mila: runs/evaluation-11708896/{summary.json,batches.jsonl}. The read-only evaluator is preparation-20261114/evaluate.py; the evaluated checkpoint is runs/convergence-11706469/state.pt. Local audit copies are under output/pretraining/validation-audit in the ChatGPT artifact workspace. The trained checkpoint and source snapshot were left unchanged.

## Full training launch and hyperparameters, November 14, 2026

Full training job 11710024 is authorized for 100,000 steps, approximately 800,000 chain presentations or 2.85 passes over the training split. It starts from the same seed, not from the exhausted 4,000-step schedule. Job 11710026 depends on successful completion and repeats the full 1,668-chain evaluation and the paired decoder-input diagnostics. Initial submissions 11709261 and 11709262 were cancelled while pending so GPU telemetry could be included from startup.

| Setting | Engineering pilot 11706389 | Convergence pilot 11706469 | Full run 11710024 |
| --- | ---: | ---: | ---: |
| Optimizer steps | 200 | 4,000 | 100,000 |
| Peak learning rate | 0.0001 | 0.0001 | 0.0001 |
| Linear warmup steps | 20 | 500 | 500 |
| Schedule after warmup | Cosine to zero | Cosine to zero | Cosine to zero |
| Chains per batch | 8 | 8 | 8 |
| Weight decay | 0.01 | 0.01 | 0.01 |
| Gradient norm clipping | 5 | 5 | 5 |
| Validation interval | 50 | 250 | 1,000 |
| Validation batches | 4 | 16 | 32 |
| Checkpoint interval | 50 | 250 | 1,000 |
| Metric logging interval | 10 | 50 | 50 |
| Loader workers | 2 | 2 | 2 |

Shared settings: AdamW; BF16 training and FP32 validation; seed 230224; 50% masking; InfoNCE temperature 0.1; contrastive, reconstruction and VQ loss weights all 1; geometry and chemistry weights both 1; VQ commitment 0.25; 1,024 codes of dimension 64; feature dimension 128; four atomic layers of width 128; two surface point layers with 16 neighbors and a 3 A cutoff; two surface transformer layers with four heads; two decoder layers; 32 points per patch; downsample ratio 0.2; maximum 4,096 patches; atomic neighborhood radius 8 A; 16 RBF bins; atomic RBF cutoff 5 A; patch bias cutoff 20 A; identity export of mean-pooled atomic features. Surface-generation settings remain unchanged and are included in each config.json.

These are evidence-supported baseline settings, not a demonstrated optimum. The convergence pilot used 51.28 GiB peak allocated GPU memory, supporting batch size eight on an 80 GB A100. Its sampled gradient norms exceeded the clip threshold in 49 of 50 logged steps after step 1,500, despite improving validation. Retain clipping and the tested learning rate; clipping frequency alone does not establish that the rate is too high. Retain the tested 500-step warmup, masking, architecture and loss weights to isolate the longer schedule. A true hyperparameter comparison needs equal-budget, matched-seed experiments, preferably repeated seeds, rather than changing settings mid-run based on total loss alone.

The full job requests one A100 80 GB, four CPUs, 32 GB host memory and a four-day limit in the preemptible long partition. The pilot suggests roughly two days of GPU time, but input stalls, validation overhead and preemption can change this. Preflight pipeline and CUDA tests gate training. Source is frozen at $SCRATCH/Antibody-Antigen-Prediction-Project/full-preparation-20261114. Resume uses the same source, configuration and worker count. Time-limit interruptions checkpoint and request requeue. The run is $SCRATCH/Antibody-Antigen-Prediction-Project/runs/full-11710024; the Slurm log is ~/pretrain-logs/pretrain-full-11710024.out.

Monitoring adds per-component pre-clipping gradient norms and pre-update parameter norms for the atomic encoder, surface encoder, quantizer and decoder, plus clipping scale, active-code count and dominant-code fraction. Data wait measures elapsed time acquiring the next batch, excluding the preceding validation and checkpoint writes. GPU telemetry samples only the allocated GPU every five seconds into gpu.jsonl: kernel-active utilization, memory activity, used/total memory, power and temperature. The cluster dashboard refreshes every sixty seconds. Local copies remain snapshots.

GPU utilization is the fraction of the device's short sample period with a kernel active, not the fraction of peak compute throughput achieved. Five-second polling gives samples, not continuous coverage. Interpret utilization alongside data-wait time and end-to-end throughput. High sustained utilization is desirable; persistent low utilization with long batch waits points to an input bottleneck. Do not raise batch size merely to maximize the utilization number because it changes contrastive negatives and peak memory. Investigate sustained validation deterioration, alignment returning toward chance, code diversity collapse, or one component dominating gradients; do not retune automatically on individual noisy points. Nonfinite gradients fail the run.

Preflight 11710038 passed 20 pipeline/CUDA checks (one slow memorization test omitted) and the real allocated-GPU telemetry check. Initial telemetry preflight 11710033 exposed remapped device indices; the monitor now selects the sole visible GPU by UUID and refuses ambiguous multi-GPU visibility without an explicit UUID. Full job 11710024 was released after verification.

Partition update: at the user's request, pending training job 11710024 was moved in place from long to main. Evaluation job 11710026 was already on main. Both job IDs and the afterok dependency are unchanged. The four-day training limit fits main's verified five-day maximum. This supersedes the partition choice above; the original source snapshot launch script records the original submission.
