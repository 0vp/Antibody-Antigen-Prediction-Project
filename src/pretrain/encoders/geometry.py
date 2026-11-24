"""SE(3)-invariant geometric descriptors shared by both encoders.

Two descriptor sets live here, and both are invariant to any global rotation and
translation because they are built only from distances and from angles between vectors
that all transform together:

* ``GaussianBasis`` expands a scalar distance into a smooth radial basis;
* ``point_pair_features`` describes an ordered pair of oriented points by the four
  quantities that determine it up to a rigid motion.

The design specification parameterises the surface convolution by
``p_ij = (x_i - x_j)^T (n_i + u_i + o_i)`` for a local frame ``(n_i, u_i, o_i)``. It
never says how to build the tangent vectors ``u_i`` and ``o_i``, and there is no way to
choose them from a normal alone without either breaking rotation invariance (picking a
fixed world vector) or leaving a free rotation about the normal. The point-pair feature
used here is the standard complete invariant for that same information, so it carries
the geometry the specification intends with no gauge ambiguity. Recorded in
``docs/research/pretrain_deviations.md``.
"""

import torch
from torch import Tensor, nn


class GaussianBasis(nn.Module):
    """Expand distances into equally spaced Gaussian radial basis functions.

    Centres are fixed, not learned, so the expansion is a deterministic reparameterisation
    of the distance rather than another thing to fit.
    """

    def __init__(self, bins: int, cutoff: float):
        super().__init__()
        if bins < 1:
            raise ValueError("bins must be at least 1")
        if cutoff <= 0.0:
            raise ValueError("cutoff must be positive")
        self.bins = bins
        self.cutoff = cutoff
        centers = torch.linspace(0.0, cutoff, bins)
        # One spacing of width keeps neighbouring bases overlapping without smearing.
        width = cutoff / max(bins - 1, 1)
        self.register_buffer("centers", centers)
        self.register_buffer("width", torch.tensor(width))

    def forward(self, distances: Tensor) -> Tensor:
        """Expand ``[E]`` distances into ``[E, bins]`` activations in ``(0, 1]``."""
        if distances.ndim != 1:
            raise ValueError("GaussianBasis expects a [E] vector of distances")
        offset = distances.unsqueeze(-1) - self.centers
        return torch.exp(-0.5 * (offset / self.width) ** 2)


def pairwise_distances(positions: Tensor, edge_index: Tensor) -> Tensor:
    """Distance along every directed edge.

    Input: ``[N, 3]`` positions and ``[2, E]`` endpoint indices. Output: ``[E]``
    distances. Computing these from coordinates, rather than reading a stored column,
    is what makes the encoder's rotation invariance a property of the model instead of
    a property of the file it was given.
    """
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must be [N, 3]")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must be [2, E]")
    delta = positions[edge_index[0]] - positions[edge_index[1]]
    return torch.linalg.vector_norm(delta, dim=1)


def point_pair_features(
    source_points: Tensor,
    source_normals: Tensor,
    target_points: Tensor,
    target_normals: Tensor,
    eps: float = 1.0e-8,
) -> Tensor:
    """Describe ordered pairs of oriented points invariantly.

    Input: four ``[..., 3]`` tensors giving each pair's positions and unit normals.
    Output: ``[..., 4]`` features ``(d, n_s . u, n_t . u, n_s . n_t)`` where ``u`` is the
    unit vector from source to target and ``d`` its length.

    Guarantee: applying one rotation and translation to all four inputs leaves the
    output unchanged, since ``d`` is a distance and the other three are dot products of
    co-rotating vectors. Coincident points yield a zero direction and hence zero
    angular terms rather than a division by zero.
    """
    delta = target_points - source_points
    distance = torch.linalg.vector_norm(delta, dim=-1)
    direction = delta / distance.clamp(min=eps).unsqueeze(-1)
    return torch.stack(
        [
            distance,
            (source_normals * direction).sum(-1),
            (target_normals * direction).sum(-1),
            (source_normals * target_normals).sum(-1),
        ],
        dim=-1,
    )


def sinusoidal_positions(length: int, width: int, device: torch.device) -> Tensor:
    """Absolute sinusoidal positional encodings for an ordered sequence.

    Input: sequence ``length`` and an even embedding ``width``. Output ``[length, width]``.
    Used to encode a patch's rank along the Morton curve, which is the only ordering a
    surface point cloud has.
    """
    if width % 2:
        raise ValueError("width must be even")
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    step = torch.arange(0, width, 2, device=device, dtype=torch.float32)
    frequency = torch.exp(-step * (torch.log(torch.tensor(10000.0, device=device)) / width))
    angles = position * frequency
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
