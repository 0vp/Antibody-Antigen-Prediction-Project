# Compute choices for preprocessing

Checked November 6, 2026. Optimize cost per successfully processed example while preserving
the same data and quality policy. Smaller compute is acceptable when it does not change
results; silently dropping atoms, lowering mapping quality, or skipping quality checks is not.

## Stage choices

| Stage | Starting compute | Escalation condition |
| --- | --- | --- |
| Metadata, splits, parsing, correspondence, observed labels | VM CPU and configured remote storage | Measured CPU/RAM/throughput bottleneck |
| Template chemistry, spatial neighbors, accessibility and augmentation | VM CPU, bounded parallel workers | Measured throughput or memory requires a different VM |
| Frozen PLM embeddings or GPU surface code | One L4, preferably interruptible for resumable work | Model/sequence lengths exceed VRAM or cost per example is worse |
| AlphaFold inference | Existing RTX PRO 6000 access if inexpensive; otherwise assess one A100 80 GB or G4 RTX PRO 6000 | A concrete predicted-structure dataset is needed and the software stack is verified |

Core experimental-structure processing does not depend on AlphaFold. Predicted structures
are an additional documented component. A lower hourly rate is not necessarily lower total
cost: use a small representative batch to measure peak memory, runtime and cost before
scaling. Keep CPU-only search/IO off a paid idle GPU where possible.

## Executed bounded embedding job

The first frozen-feature job used project `bb-bbq`, zone `us-east1-d`, instance `qasim-l4`:

| Setting | Recorded value |
| --- | --- |
| Provisioning | Spot, interruptible |
| Machine | `g2-standard-8`: one NVIDIA L4 24 GB, 8 vCPU, 32 GB RAM |
| Boot disk | 150 GB, auto-delete enabled |
| Lifetime bound | Eight-hour maximum run duration, termination action `DELETE` |
| Output policy | Atomic per-sequence NPZ checkpoints; verified outputs transferred to T9 |
| First pass | 6,084 unique full sequences, 1,399,444 residues, 665.5 seconds for the GPU inference run |
| Baseline | `facebook/esm2_t33_650M_UR50D`, revision `08e4846e537177426273712802403f7ba8261b6c` |

Both antibody and antigen sequences use the same frozen ESM2 baseline. This is not the
proposed CS224W AbCDR-ESM2 paired-antibody extension or a verified reproduction of the
original SurfBind checkpoint. No AbCDR inference run or AlphaFold run is planned as part
of this baseline job. A supplemental exact-sequence pass recovered six additional sequences in 0.8 seconds
of GPU inference. The completed baseline component contains 6,090 unique sequences in
1,280-dimensional float32, with full coverage validated and both immutable cache sources
recorded in its model provenance. Final counts remain bound to the completed feature index.

The first-pass transfer archive was verified locally (approximately 6.2 GiB):
`b3867b7c83f434a108bd1bbcc830f687eecb50b143b4665593a9ac8aec3e0113` SHA-256.
`releases/v0.1.0-draft/reports/embedding-transfer-validation.json` records sequence shape,
finite values and complete positional coverage. The exact inference environment, including
`torch==2.15.0+cu132`, is frozen on the SSD at
`releases/v0.1.0-draft/provenance/embedding-environment.txt`.
Only validated feature shards and model provenance belong in the public export; full or
partial transfer archives and model weights remain excluded.

Cloud cleanup was confirmed after transfer and supplementation: the delete command
completed, a subsequent instance listing found no `qasim-l4`, and a subsequent disk listing
found no matching boot disk. No GPU instance or boot disk from this job remains. The
eight-hour lifetime and auto-delete settings bounded the run; runtime, disk and network
charges still apply. Do not infer the complete billed job cost from the 665.5-second inference
measurement, which excludes setup, transfer and idle time.

For subsequent jobs, inspect current regional quota, capacity and all-in pricing, measure a
representative batch, and record the selected machine, maximum duration, output transfer and
cleanup settings. Keep CPU-only search and I/O off paid idle GPUs where practical. Resume
only when the checkpoint fingerprint matches model/revision/inference configuration, not
merely when a sequence-named file exists. See Google's
[GPU machine documentation](https://docs.cloud.google.com/compute/docs/gpus) and
[Spot pricing](https://cloud.google.com/spot-vms/pricing) for current options.

## VM-only bulk continuation

Bulk canonical processing, bounded chi1 augmentation and all scientific/integrity validation
were moved to `qasim-l4`, project `bb-bbq`, zone `us-central1-a`, with 32 vCPU, 128 GB RAM
and a 1 TB disk. The VM has a bounded eight-hour maximum run with STOP behavior; its data
must be preserved until exact source, processed releases and code are durably transferred.
Current build/checkpoint/source manifests live under `~/data`; source code is `~/project`.
No array libraries, model inference, graph processing, Parquet or scientific validation
run on the Mac. Its serial standard-library/HF-only preview upload completed successfully
with Xet disabled and peak combined Python+uv RSS approximately 146 MiB (under the 256 MiB
termination cap). Final artifact/raw-archive transfers remain low-memory file transfers.

## Completed public handoff

All four processed components passed their independent gates and remote verification.
Public tag `v0.1.0` contains 427 immutable files totaling 67,624,966,303 bytes. The exact
130,008-file raw source subset is independently archived under
`pdb-redo-source-2026-11-06` (38,592,339,844 compressed bytes), so retaining the VM disk
is not required for source preservation. Full raw-member checksum verification ran on
the VM before upload; the source publisher also verified remote file identities and
downloaded archive byte ranges before publishing readiness.

The supervised/embedding/augmentation preview is available on T9 under
`downloads/v0.1.0-supervised-augmented/`. Its serial download/cache-copy transfer peaked
at 153,698,304 bytes RSS (about 147 MiB); no scientific processing ran locally. The full
PDB graph corpus and exact source archive are available on demand from HF. A slow optional
local PDB prefetch was cancelled and its incomplete generated cache removed.

Small final receipts, publication inventories, reports and exact source-code archive were
transferred to `metadata/compute/qasim-l4-2026-11-06/` on T9 before VM cleanup.

The `us-central1-a` VM and its 1-TB boot disk were deleted at approximately 14:58 UTC
on November 6, 2026. Subsequent all-zone queries found no `qasim-l4` instance or disk.
Their empty JSON listings and the pre-cleanup instance description are preserved with
the final receipts. No preprocessing worker remains running.
