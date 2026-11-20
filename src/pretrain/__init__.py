"""Surface-conditioned self-supervised pretraining of the atomic encoder.

The package reads the released, unlabeled ``pdb_redo`` atomic graphs, generates a
molecular surface for each chain, and trains an atomic encoder jointly with a
pretraining-only surface scaffold. The single downstream deliverable is
``pretrain.export.residue_features``: a ``[R, D]`` float32 per-residue matrix whose rows
follow the chain metadata's ``residues`` order.
"""
