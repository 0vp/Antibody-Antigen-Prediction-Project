"""The three pretraining objectives and the weighted total.

``vq`` discretises patch latents into codebook indices, which become objective B's
classification targets. ``masking`` chooses which patches to hide. ``contrastive`` is
objective A, aligning each surface patch with its own atomic region. ``reconstruct`` is
objective B, rebuilding a hidden patch's code, geometry and chemistry *from its atomic
region*, which is what pushes surface knowledge back into the atomic encoder.

None of these modules knows how the surface was built; they consume embeddings and
targets only.
"""
