# Antibody–antigen prediction project

The project combines atomic graph pretraining with partner-conditioned residue prediction. The integrated branch contains the data pipeline, pretraining code, supervised model, and matched comparison scripts.

| Task | Code | Documentation |
| --- | --- | --- |
| Prepare and verify structural data | [Data pipeline](src/data/) | [Release schema](src/data/packaging/templates/SCHEMA.md) |
| Train and export the atomic encoder | [Pretraining](src/pretrain/) | [Historical full-run configuration](docs/pretraining-runbook.md) |
| Train the supervised interaction head | [Supervised trainer](src/training/train.py) | [Interaction head and controls](docs/models/interaction-head.md) |
| Compare surface and atomic models on Mila | [Benchmark scripts](scripts/benchmark/) | [Pilot protocol and results](docs/benchmarks/2026-11-20.md) |

Install with `uv sync --locked --extra model`. Run the test suite with `uv run pytest -q`.
