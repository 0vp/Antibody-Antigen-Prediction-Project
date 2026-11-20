"""The atomic encoder we keep and the surface encoder we discard.

``atomic.AtomicEncoder`` is the deliverable: it consumes a batched atomic graph and
produces per-atom features that pool into the exported per-residue matrix. It is
provably invariant to global rotation and translation, because every input it reads is
either a scalar atom property or an interatomic distance.

``surface.SurfaceEncoder`` exists only during pretraining. It embeds the generated
surface so the objectives can force the atomic encoder to predict it, and it is thrown
away at export time.
"""
