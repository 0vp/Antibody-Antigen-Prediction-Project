"""Every tunable constant of the pretraining stage, in two frozen dataclasses.

No other module hard-codes a tunable. Physical reference tables that are literature
values rather than choices (van der Waals radii, the Kyte-Doolittle scale) live beside
their single consumer in ``surface/`` and are not configuration.

Defaults follow the design specification's appendix. Two deliberate deviations from the
specification's surface mathematics are recorded in
``docs/research/pretrain_deviations.md`` and implemented here:

1. The signed distance function subtracts a per-atom van der Waals radius, so the level
   set is the solvent-accessible offset surface. With the specification's formula, which
   omits radii, a lone atom's ``level = 0`` isosurface collapses onto the atom centre
   instead of forming the sphere of radius ``r_vdw + probe`` its own oracle test demands.
2. ``level`` is an offset *added to* ``probe_radius`` rather than an absolute isovalue,
   which keeps the specification's documented default of ``0.0`` meaningful.
"""

from dataclasses import dataclass

#: Shipped ``edge_type`` codes. 0 is a covalent bond, 1 a same-partner spatial neighbour.
COVALENT_EDGE = 0
SPATIAL_EDGE = 1

#: Splits the pretraining stage may read. ``test`` is withheld by policy, never read.
READABLE_SPLITS = ("train", "validation")

#: Autocast precisions ``PretrainConfig.amp_dtype`` may name.
AMP_DTYPES = ("bfloat16", "float16", "float32")


@dataclass(frozen=True)
class SurfaceConfig:
    """Geometry of the generated molecular surface.

    All lengths are Angstrom. Every field below is tagged with where its value comes
    from, so a reader can reproduce or challenge each choice:

    * ``[spec]``  - fixed by the design specification's appendix;
    * ``[tuned]`` - changed from the specification, with the measurement that forced it
      recorded in ``docs/research/pretrain_deviations.md``;
    * ``[impl]``  - an engineering knob the specification and the paper leave open;
      chosen here and documented, never hard-coded at a call site.
    """

    probe_radius: float = 1.4
    """[spec] Solvent probe radius added to each atom's van der Waals radius."""

    level: float = 0.0
    """[spec] Extra isovalue offset beyond ``probe_radius``; the level set is their sum."""

    points_per_atom: int = 20
    """[spec] Candidate points sampled around each atom before projection and pruning."""

    sdf_sigma: float = 0.3
    """[tuned] Smooth-minimum bandwidth of the signed distance function.

    The specification's appendix pins 1.0, which was measured to inflate the surface
    badly: on chain 108l:A the median distance from a surface point to the nearest van
    der Waals sphere was 2.89 A instead of the correct ``probe_radius`` of 1.40 A,
    because the log-sum-exp of many comparable atoms sits well below their hard minimum.
    At 0.3 the measured median is 1.56 A. See ``docs/research/pretrain_deviations.md``.
    """

    project_steps: int = 20
    """[spec] Fixed-point iterations projecting a candidate point onto the level set."""

    project_tolerance: float = 1.0e-3
    """[impl] Residual ``|phi - level|`` at or below which projection has converged."""

    dedup_radius: float = 0.7
    """[spec] Points closer than this to an already-kept point are discarded as duplicates."""

    curvature_radius: float = 2.0
    """[impl] Radius of the neighbourhood used to estimate curvature from normal variation.

    Neither the specification nor the paper fixes a neighbourhood size. 2.0 A spans
    roughly three point spacings at ``dedup_radius = 0.7``, enough neighbours for a
    stable mean while staying local. The estimator's analytic sphere value is
    ``curvature_radius^2 / (4 r^2)``, so changing this rescales curvature by a known
    constant and does not change its ordering across the surface.
    """

    point_batch: int = 1024
    """[impl] Points evaluated per signed-distance chunk, bounding peak memory."""

    sdf_cutoff: float = 12.0
    """[impl] Atoms farther than this from a chunk's bounding box are omitted from its signed
    distance. Their summand is at most ``exp(-(cutoff - r_max)/sigma)`` of the nearest
    atom's, so the omission is numerically negligible; the surface tests measure the
    resulting displacement against an exact evaluation rather than assuming it."""

    hbond_sigma_degrees: float = 45.0
    """[impl] Angular width of the hydrogen-bond orientation term, in degrees.

    The paper assigns each vertex "a value from a Gaussian distribution depending on the
    orientation between the heavy atoms" without stating a width. 45 degrees puts an
    ideally aligned point at 1.0 and a perpendicular one at ``exp(-2) = 0.135``, which
    reproduces the paper's stated [-1, 1] range with a clear directional preference.
    """

    def __post_init__(self) -> None:
        """Reject configurations that cannot produce a usable surface."""
        if self.probe_radius <= 0.0:
            raise ValueError("probe_radius must be positive")
        if self.probe_radius + self.level <= 0.0:
            raise ValueError("probe_radius + level must be positive")
        if self.points_per_atom < 1:
            raise ValueError("points_per_atom must be at least 1")
        if self.sdf_sigma <= 0.0:
            raise ValueError("sdf_sigma must be positive")
        if self.project_steps < 1:
            raise ValueError("project_steps must be at least 1")
        if self.project_tolerance <= 0.0:
            raise ValueError("project_tolerance must be positive")
        if self.dedup_radius <= 0.0:
            raise ValueError("dedup_radius must be positive")
        if self.curvature_radius <= 0.0:
            raise ValueError("curvature_radius must be positive")
        if self.point_batch < 1:
            raise ValueError("point_batch must be at least 1")
        if self.sdf_cutoff <= 0.0:
            raise ValueError("sdf_cutoff must be positive")
        if not 0.0 < self.hbond_sigma_degrees <= 180.0:
            raise ValueError("hbond_sigma_degrees must lie in (0, 180]")

    @property
    def target_level(self) -> float:
        """The isovalue projected onto: a lone atom yields radius ``r_vdw + this``."""
        return self.probe_radius + self.level


@dataclass(frozen=True)
class PretrainConfig:
    """Encoders, objectives and optimisation of the pretraining run."""

    export_projection: str = "identity"
    """Export pooled atomic features; linear_norm supports legacy checkpoints."""

    feature_dim: int = 128
    """``D``: width of every encoder output and of the exported per-residue feature."""

    # -- Atomic encoder (the keeper) ------------------------------------------------
    atom_layers: int = 4
    """Message-passing layers ``L`` of the atomic encoder."""

    atom_hidden: int = 128
    """Hidden width inside each atomic message-passing layer."""

    rbf_bins: int = 16
    """Radial basis functions encoding interatomic distance."""

    rbf_cutoff: float = 5.0
    """Upper edge of the radial basis expansion, matching the release's 5 A radius."""

    # -- Surface encoder (pretraining-only scaffold) --------------------------------
    point_layers: int = 2
    """``L1``: quasi-geodesic convolution layers over surface points."""

    point_neighbors: int = 16
    """[impl] Points aggregated per quasi-geodesic convolution neighbourhood."""

    point_cutoff: float = 3.0
    """[impl] Gaussian window width of the quasi-geodesic convolution, in Angstrom.

    At ``dedup_radius = 0.7`` the surface carries roughly two points per Angstrom of
    arc, so the 16 nearest neighbours of a point span about 3 A. Matching the window to
    that span gives the nearest neighbours most of the weight while letting the operator
    degrade smoothly where the cloud thins.
    """

    patch_bias_cutoff: float = 20.0
    """[impl] Upper range of the radial basis that biases patch attention, in Angstrom.

    Patch centres on a typical chain are separated by up to a few tens of Angstrom, so
    this spans the useful range of the relative positional encoding; pairs beyond it
    all fall in the last basis bin and are treated as uniformly distant.
    """

    surface_layers: int = 2
    """``L2``: SurfFormer self-attention layers over Morton-ordered patches."""

    surface_heads: int = 4
    """Attention heads per SurfFormer layer."""

    patch_size: int = 32
    """``Kp``: surface points gathered per patch."""

    downsample_ratio: float = 0.2
    """``rho``: fraction of surface points promoted to patch centres by farthest-point
    sampling."""

    atom_region_radius: float = 8.0
    """``R_region``: atoms within this distance of a patch centre form its atomic
    region."""

    max_patches: int = 4096
    """[impl] Hard ceiling on patches per chain, bounding the SurfFormer's memory.

    Patch attention builds a dense ``[G, M, M, rbf_bins]`` bias, so peak memory grows
    as ``G * M^2`` with nothing in the data to bound it: the corpus reaches 3,450
    residues, i.e. ``M ~ 18,000``, which needs over 100 GB for a single chain and
    exhausts any single GPU. Measured peak for the full model at ``graphs_per_batch=4``
    is 24.6 GB at ``M=4,170`` and 52.3 GB at ``M=6,367``, with ``M=7,820`` out of
    memory on an 80 GB card.

    Capping costs little because farthest-point sampling is greedy: the first ``n``
    centres of a longer run are exactly the centres a run of length ``n`` would have
    produced, so a cap yields a uniformly coarser cover of the *whole* surface rather
    than a crop of part of it. At 4,096 only 1.34% of chains are capped and 99.08% of
    all patches in the corpus survive; the ceiling is what makes a larger
    ``graphs_per_batch`` affordable, which objective A benefits from directly.
    """

    # -- Objectives -----------------------------------------------------------------
    mask_ratio: float = 0.5

    checkpoint_surface: bool = False
    """Recompute the surface transformer in backward instead of storing it.

    Each layer holds a ``[G, heads, M, M]`` attention tensor for the backward pass,
    which at the 4,096-patch cap is gigabytes per layer. With
    ``mask_before_context`` the stack runs twice and an 80 GB card runs out. Costs
    roughly a third more time per step and changes no result.
    """

    mask_before_context: bool = False
    """Hide masked patches from the surface transformer before objective B reads it.

    With ``False`` the surface encoder attends over every patch and only then are
    patches hidden, so a visible patch token can already carry its hidden neighbours'
    content through overlap and attention. Measured on run ``full-11710024``, that let
    the decoder ignore the atoms entirely: zeroing the atomic region features *lowered*
    the total loss by 2.4%. With ``True`` a patch cannot attend to a hidden patch, so
    the only route from a hidden patch to the decoder runs through its atoms, which is
    the operator this stage is supposed to learn.
    """
    """``delta``: fraction of patches masked for reconstruction."""

    codebook_size: int = 1024
    """``K``: vector-quantiser codebook entries."""

    code_dim: int = 64
    """``d_c``: dimension of each codebook vector."""

    vq_mode: str = "hard"
    """``hard`` is nearest-neighbour VQ with a commitment loss; ``relaxed`` is the
    paper's discrete-VAE form.

    SurfBind samples a masked patch's code through a Gumbel-Softmax relaxation and
    regularises the posterior toward a uniform prior over the codebook. That KL term is
    what makes collapse expensive, and the hard formulation has no equivalent: run
    ``full-11710024`` ended with 28 of 1,024 codes carrying every patch, which turned
    objective B's target into a near-constant.
    """

    gumbel_temperature: float = 1.0
    """Relaxation temperature for ``vq_mode="relaxed"``; lower is closer to a hard pick."""

    commitment: float = 0.25
    """``beta``: weight of the vector-quantiser commitment term."""

    temperature: float = 0.1
    """``tau``: InfoNCE temperature."""

    lambda_contrastive: float = 1.0
    """``lambda_1``: weight of objective A."""

    lambda_reconstruct: float = 1.0
    """``lambda_2``: weight of objective B."""

    code_loss_weight: float = 1.0
    """Weight of masked code prediction within reconstruction."""

    lambda_vq: float = 1.0
    """``lambda_vq``: weight of the quantiser loss."""

    alpha_geo: float = 1.0
    """Weight of the geometry term inside objective B."""

    alpha_chem: float = 1.0
    """Weight of the chemistry term inside objective B."""

    decoder_layers: int = 2
    """Self-attention layers of the masked-patch decoder."""

    # -- Optimisation -----------------------------------------------------------------
    amp_dtype: str = "bfloat16"
    """[impl] Autocast precision: ``bfloat16``, ``float16`` or ``float32``.

    bfloat16 is the default because every GPU this project targets on the Mila cluster
    (A100, L40S, H100) supports it natively and it needs no loss scaling, so the step
    is numerically simpler than float16. ``float32`` disables autocast entirely.
    """

    learning_rate: float = 1.0e-4
    weight_decay: float = 1.0e-2
    grad_clip: float = 5.0
    warmup_steps: int = 500
    max_steps: int = 100_000

    graphs_per_batch: int = 8
    """[impl] Chains per optimisation step.

    Objective A draws its negatives from the batch, so this is a quality parameter and
    not only a throughput one: doubling it doubles the number of patches each patch is
    told apart from. The ceiling is memory, since patch attention costs about
    ``graphs_per_batch * max_patches^2``. Measured for the full model: 23.7 GB at
    ``(4, 4096)`` and 47.5 GB at ``(8, 4096)``, so 8 fits an 80 GB a100l and 4 is the
    most a 48 GB l40s will take. Raised from the specification's implicit 4 because the
    job now requests an a100l.
    """
    checkpoint_every: int = 1_000
    log_every: int = 50
    seed: int = 230224

    def __post_init__(self) -> None:
        """Reject configurations that cannot form a well-defined objective."""
        if self.export_projection not in ("identity", "linear_norm"):
            raise ValueError("Unknown export_projection")
        positive_ints = {
            "feature_dim": self.feature_dim,
            "atom_layers": self.atom_layers,
            "atom_hidden": self.atom_hidden,
            "rbf_bins": self.rbf_bins,
            "point_layers": self.point_layers,
            "point_neighbors": self.point_neighbors,
            "surface_layers": self.surface_layers,
            "surface_heads": self.surface_heads,
            "patch_size": self.patch_size,
            "max_patches": self.max_patches,
            "codebook_size": self.codebook_size,
            "code_dim": self.code_dim,
            "decoder_layers": self.decoder_layers,
            "max_steps": self.max_steps,
            "graphs_per_batch": self.graphs_per_batch,
            "checkpoint_every": self.checkpoint_every,
            "log_every": self.log_every,
        }
        for name, value in positive_ints.items():
            if value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.feature_dim % self.surface_heads:
            raise ValueError("feature_dim must be divisible by surface_heads")
        for name in ("rbf_cutoff", "point_cutoff", "patch_bias_cutoff"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if not 0.0 < self.downsample_ratio <= 1.0:
            raise ValueError("downsample_ratio must lie in (0, 1]")
        if self.atom_region_radius <= 0.0:
            raise ValueError("atom_region_radius must be positive")
        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError("mask_ratio must lie strictly inside (0, 1)")
        if self.commitment < 0.0:
            raise ValueError("commitment must not be negative")
        if self.vq_mode not in ("hard", "relaxed"):
            raise ValueError("vq_mode must be 'hard' or 'relaxed'")
        if self.gumbel_temperature <= 0.0:
            raise ValueError("gumbel_temperature must be positive")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be positive")
        for name in (
            "lambda_contrastive",
            "lambda_reconstruct",
            "lambda_vq",
            "code_loss_weight",
            "alpha_geo",
            "alpha_chem",
            "weight_decay",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must not be negative")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.grad_clip <= 0.0:
            raise ValueError("grad_clip must be positive")
        if self.amp_dtype not in AMP_DTYPES:
            raise ValueError(f"amp_dtype must be one of {sorted(AMP_DTYPES)}")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must not be negative")
        if self.warmup_steps >= self.max_steps:
            raise ValueError("warmup_steps must be smaller than max_steps")
