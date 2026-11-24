"""Molecular surface generation from atom coordinates alone.

The released pdb_redo graphs ship no surface and no SASA, so this package builds one:
a smooth signed-distance level set sampled as an oriented point cloud, per-point
chemistry, a farthest-point patch partition, and the exact atom-region correspondence
that supplies the pretraining supervision. Every function here is pure: it takes arrays
and configuration and returns arrays, and knows nothing about encoders or objectives.
"""
