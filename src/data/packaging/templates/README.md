---
license: other
license_name: source-dependent
license_link: https://huggingface.co/datasets/triad/atomic-epitope-structures/blob/main/LICENSES.md
task_categories:
  - graph-ml
tags:
  - biology
  - antibody
  - epitope-prediction
  - protein-structure
---

# Atomic epitope data build scaffold

**This directory is a live draft, not a published training release.** Empty folders are
planning scaffolds and are not available components. Read `release.json` for build state.

The final allowlisted exporter generates a separate dataset card from completed indices
and measured counts under `PROJECT_DATA_ROOT/exports/<release-id>/`. Never upload this
whole live working directory: it can include intermediate examples, unfinished files,
source-recovery provenance and embedding transfer archives.

See the repository's `docs/data/README.md` for export, validation and publication commands.
The implemented schema and processing guide are in this package's `SCHEMA.md` and
`PROCESSING.md` templates and accompany every frozen export.

The data contract keeps supervised SAbDab2 graphs/labels, unlabeled PDB-REDO chain graphs,
and optional ESM2 features independent. No AlphaFold prediction, surface point cloud,
repair, relaxation, or conformer augmentation is supplied by creating this scaffold.
SASA is an accessibility annotation, not a surface representation. ESM2 t33 650M for both
partners is a baseline; the proposed AbCDR-ESM2 antibody extension is a separate absent
optional component. No state-of-the-art model performance is claimed by preprocessing.

Source attribution and component-specific terms are in `LICENSES.md`. Public hosting is
authorized for the project destination, but this scaffold does not upload or mark data ready.
