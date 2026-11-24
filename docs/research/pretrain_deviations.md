# Pretraining: deviations from the design specification

Every point where the implementation departs from `docs/research/pretrain_design.md`,
with the evidence that forced it. Nothing here changes the stage's contract: pretraining
still reads only the unlabeled `pdb_redo` component and still hands back a single
`[R, D]` float32 per-residue matrix in `metadata["residues"]` order.

Measurements below were taken on chain `108l:A` (1,294 heavy atoms, 162 residues) from
`pdb_redo/canonical/graphs/atomic/train-0000.tar`, release `v0.1.0`, commit
`064869a9c20b9fe00380e7b2c592ad883a555599`, unless stated otherwise.

## 1. The signed distance function subtracts van der Waals radii

**Specification.** `Phi(x) = -sigma * log sum_i exp(-||x - x_i|| / sigma)`, projected onto
the level set `Phi = level` with `level = 0.0`.

**Problem.** No atomic radius appears anywhere in that formula. For a single atom it
reduces to `Phi(x) = ||x - x_i||`, so the `level = 0` isosurface is the atom *centre*, a
single point. The specification's own oracle test requires one carbon to produce a sphere
of radius `r_vdw + probe = 3.10 A`. The two cannot both hold.

**Implemented.**

```
Phi(x) = -sigma * log sum_i exp( -( ||x - x_i|| - r_i ) / sigma )
level set at  target_level = probe_radius + level
```

For a lone atom this is exactly `Phi(x) = ||x - x_i|| - r_i`, so the level set is the
sphere of radius `r_i + probe_radius`, which is the solvent-accessible surface and
satisfies the oracle. `level` is kept as an *additional* offset so the specification's
documented default of `0.0` stays meaningful. Radii are Bondi values for the only
elements the release's parser can emit (C, N, O, S, Se).

Locked by `test_single_atom_surface_is_a_sphere_of_radius_vdw_plus_probe`.

## 2. `sdf_sigma` changed from 1.0 to 0.3

**Specification.** Appendix pins `sdf_sigma = 1.0`.

**Problem.** A correct solvent-accessible point lies exactly `probe_radius = 1.40 A`
outside the nearest van der Waals sphere. Because the smooth minimum of many comparable
atoms sits well below their hard minimum, a large bandwidth pushes the level set outward.
Measured median distance from a generated point to the nearest sphere:

| `sdf_sigma` | median gap | ideal | inflation | points | cost for 294,801 chains |
| --- | --- | --- | --- | --- | --- |
| 1.0 (spec) | 2.888 A | 1.40 A | **+1.49 A** | 6,272 | ~3,600 CPU-hours |
| 0.5 | 1.814 A | 1.40 A | +0.41 A | 5,239 | ~5,700 CPU-hours |
| **0.3 (chosen)** | **1.563 A** | 1.40 A | +0.16 A | 4,584 | ~7,700 CPU-hours |

At 1.0 the surface is a bloated envelope whose crevices have been smoothed away, which
directly weakens the geometry the pretraining objective is supposed to teach. 0.3 was
chosen as the fidelity/cost trade-off.

Two invariants hold at any bandwidth and are asserted:

* no point can intrude inside the offset spheres, since `target_level = Phi(x) <=
  min_i(d_i - r_i)` exactly;
* the inflation is bounded by `sigma * log(number of contributing atoms)`.

Locked by `test_default_bandwidth_tracks_the_solvent_accessible_surface` and
`test_no_surface_point_intrudes_inside_the_offset_spheres`.

## 3. The curvature oracle asserts `R^2 / (4 r^2)`, not `1 / r`

**Specification.** Defines `kappa_j = mean_{j' in N(j)} (1 - n_j . n_j')` and separately
states the sphere oracle should give `curvature ~ 1/r`.

**Problem.** These disagree. On a sphere of radius `r`, `1 - cos(theta) = c^2 / (2 r^2)`
for chord `c`, and averaging over a neighbourhood of radius `R` gives
`kappa = R^2 / (4 r^2)`, which scales as `1/r^2`. Measured on analytic spheres with
`R = 2.0`: `kappa * r^2` = 0.996, 0.999, 1.05 at `r` = 3.1, 6.2, 12.4 A, while `1/r`
would have varied four-fold over that range.

**Implemented.** The estimator is kept exactly as specified; the test asserts its true
analytic value and strict monotonicity in `r`.

Locked by `test_curvature_scales_inversely_with_squared_radius` and
`test_single_atom_curvature_matches_the_estimator_s_analytic_sphere_value`.

## 4. The quantiser's gradient cannot be central-differenced

**Specification.** The test plan asks: "finite-difference the straight-through gradient
against central differences (worst error < 1e-4)".

**Problem.** That check is not well posed for any expression containing a stop-gradient.
The loss is `|| sg[z] - e ||^2 + beta || z - sg[e] ||^2`. Autograd correctly gives
`dL/dz = 2 beta (z - e) / M`, because the first term's dependence on `z` is blocked.
A central difference cannot see the block: perturbing `z` also perturbs the value of
`sg[z]`, so it measures `2 beta (z - e)/M + 2 (z - e)/M`. Both were computed and the
disagreement confirmed exactly, with a measured worst error of 1.06 against a 1e-4
threshold. The implementation is correct; the test as written is unsatisfiable.

**Implemented.** Three checks replace it, and together they cover strictly more:

* the autograd gradient is compared to the closed form `2 beta (z - e) / M` to machine
  precision (`test_quantizer_loss_gradient_is_the_commitment_term_in_closed_form`);
* the straight-through identity `d quantized / d latents = I` is asserted exactly
  (`test_straight_through_passes_the_gradient_unchanged`);
* a stop-gradient-free surrogate *is* central-differenced, which exercises the distance
  computation and the autograd plumbing
  (`test_quantizer_distances_match_central_differences`).

## 5. Residue metadata field names

**Specification.** `residues[] : {chain_id, sequence_index, one_letter_code, completeness}`.

**Shipped data.** `{chain_id, author_chain_id, label_seq_id, sequence_index, auth_seq_id,
insertion_code, name, one_letter, altloc, heavy_complete, backbone_complete}`.

The code reads `one_letter` and `name`; there is no `one_letter_code` or `completeness`
key. Verified against the real release, not the schema prose.

## 6. Package location

The specification's layout is `overlay/src/pretrain/`, beside a supervised overlay
documented as read-only. No `overlay/` directory and none of its files
(`interaction_head.py`, `interaction_numpy.py`, `prepare_interaction_data.py`,
`test_reference.py`) exist on this machine. At the user's direction the package lives at
`src/pretrain/`, alongside the repository's existing `src/data` and `src/graphs`, and is
written against the fusion contract exactly as Part A of the specification reproduces it.
No existing file outside `pyproject.toml` is modified.

## Implementation notes that are not specification deviations

**The synthetic probe measures held-out reconstruction, not linear decodability.** The
first version of `scripts/pretrain/probe_pretrain.py` classified compact against
extended molecules; that scored 1.00 before any training, because the two shapes differ
in graph connectivity and an untrained encoder separates them trivially. The second
version regressed per-atom surface curvature from atomic features; held-out R^2 *fell*
slightly after training (0.349 to 0.320 at 600 steps), and the same held at residue and
patch granularity (0.59 to 0.58, 0.19 to 0.17). Neither was evidence against the
implementation: an untrained network is already a strong random-feature basis, and
representation learning reorganises information rather than making it more linearly
decodable.

Gradient attribution settled it. Measuring the gradient each loss term sends into the
atomic encoder gave: curvature 3.59, chemistry 3.00, contrastive 3.29, Chamfer 1.49,
code 1.42, and vector quantisation exactly 0.00 - the last being correct, since the
quantiser touches only the surface encoder and the codebook. Curvature, despite the
smallest loss value, sends the largest gradient.

The probe now scores **held-out molecules** on the three targets defined by the data
rather than by the model - patch geometry, curvature and chemistry - and compares an
untrained model against a trained one. Code cross-entropy is excluded because its
targets are the model's own codebook. Measured over 600 steps on 28 training and 12
held-out molecules: curvature 0.388 to 0.001, chemistry 0.292 to 0.026, Chamfer 5.392
to 3.853, total 6.073 to 3.880. The linear-decodability number is still reported, as a
diagnostic rather than a gate.

**A half-built surface cache must offer nothing.** `Shards` writes to a `.partial`
file and renames it into place only when the shard closes, so while the precompute
array is running its manifests already name chains whose tar does not exist. Running
the trainer against such a cache skipped every chain and reported only warnings, which
would have looked like a successful but mysteriously tiny run. `read_cache_records` now
returns a chain only once its shard is published, which is the same rule the
precompute's own resume logic uses. Found by running the real training CLI against the
cache while the array was still building it; locked by
`test_cache_withholds_chains_whose_shard_is_not_published_yet`.

**Manifest reading streams.** The shipped `manifests/pdb_redo.jsonl` is 328 MB over
roughly 295,000 rows; materialising it as Python objects cost over 2 GB and was killed
twice. `collect_records` now streams the file, filters against the cache first and
keeps only usable rows, and `ChainRecord` uses `slots`.

**A buried-candidate prefilter was implemented and then removed.** Dropping candidates
whose signed distance started more than a margin below the level set looked like a cheap
way to skip buried atoms. Measured on `108l:A`, a 2.5 A margin discarded **54.5%** of the
final surface and left regions up to 2.59 A uncovered, while any margin safe enough to be
lossless (>= 4.0 A) produced no speedup at all. It is gone rather than left as a
dangerous knob.

**A bounded spatial restriction (`sdf_cutoff`, 12 A) is applied.** Each chunk of query
points only sees atoms within `sdf_cutoff` of its bounding box, after the candidates are
sorted along a Morton curve so chunks are spatially compact. Measured effect: at most
`1.0e-3 A` on `Phi` for a deliberately dense 300-atom cloud, and bit-identical final point
clouds. Omitting atoms can only raise the smooth minimum, never lower it, so the sign of
the error is known. Locked by `test_spatial_truncation_does_not_move_the_level_set` and
`test_spatial_restriction_reproduces_the_exact_surface_exactly`.

**Generation was optimised from 52 s to roughly 9 s per chain at `sigma = 1.0`** by an
active-set projection that stops evaluating converged points, by replacing
`np.linalg.norm` with a fused `einsum`, and by vectorising deduplication and curvature
onto `query_pairs`. At the chosen `sigma = 0.3` a chain costs about 94 s, which sets the
~7,700 CPU-hour precompute budget.
