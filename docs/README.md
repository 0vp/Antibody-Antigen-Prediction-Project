# Documentation

Start with **[`project-report.md`](project-report.md)** — it is the complete account of
what was built, trained, measured and concluded, and every other document here either
feeds into it or supports running the thing.

## The report and its evidence

| Document | What it holds |
| --- | --- |
| [`project-report.md`](project-report.md) | **Primary.** Problem, data, architecture, both objectives, evaluation protocol, pretraining curves, results for both output heads, analysis, limitations. |
| [`experiment-registry.md`](experiment-registry.md) | Every run launched: what it tested, which frozen source snapshot it read, where its output landed. Read this to trace a number back to a job. |
| [`surfbind-comparison-plan.md`](surfbind-comparison-plan.md) | How the comparison was designed, what the baseline paper's protocol differs on, and what the RSA filter costs. Supporting detail for the report's §5 and §9. |
| [`why-atomic-underperforms.md`](why-atomic-underperforms.md) | The diagnostic work behind the report's §8: exposure statistics, decoder interventions, branch complementarity. |

## Operations

| Document | What it holds |
| --- | --- |
| [`pretraining-runbook.md`](pretraining-runbook.md) | How to launch, monitor, resume and audit a pretraining run on the cluster. |
| [`architecture.md`](architecture.md) | Module ownership and the shared data contract between preprocessing and modelling. |
| [`pretraining-progress-2026-11-09.md`](pretraining-progress-2026-11-09.md) | Dated snapshot of the pretraining stage and its first code review. Historical. |

## Presentation

| Path | What it holds |
| --- | --- |
| [`poster/`](poster/) | Conference poster source. One artboard, print-fixed at 36 × 48 inches. |

## Where the numbers live

Results are not duplicated into these documents by hand. Each run directory on the
cluster holds the `config.json` it ran under, `inputs.sha256` identifying its data, and
its own scores; `scripts/benchmark/collect_results.py` rebuilds the tables from them.
