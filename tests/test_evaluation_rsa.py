"""Relative solvent accessibility and the surface filter built on it."""

import math

import numpy as np
import pytest

from evaluation.rsa import (
    MAX_ASA_TIEN_THEORETICAL,
    SURFACE_RSA_THRESHOLD,
    relative_accessibility,
    surface_mask,
)


def test_the_table_covers_the_twenty_canonical_residues():
    assert len(MAX_ASA_TIEN_THEORETICAL) == 20
    # Glycine is the smallest and tryptophan the largest in every published scale.
    assert min(MAX_ASA_TIEN_THEORETICAL, key=MAX_ASA_TIEN_THEORETICAL.get) == "GLY"
    assert max(MAX_ASA_TIEN_THEORETICAL, key=MAX_ASA_TIEN_THEORETICAL.get) == "TRP"


def test_the_table_is_an_upper_bound_scale():
    """Tien's theoretical values exceed the older extended-tripeptide scales.

    This is the property that keeps RSA inside [0, 1]; Rose and Miller maxima are
    routinely exceeded by real structures.
    """
    rose = {"ALA": 118.1, "ARG": 256.0, "GLY": 88.1, "TRP": 266.3, "VAL": 164.5}
    for residue, value in rose.items():
        assert MAX_ASA_TIEN_THEORETICAL[residue] > value


def test_accessibility_is_the_ratio_to_the_residue_maximum():
    sasa = np.array([64.5, 137.0, 0.0])
    rsa = relative_accessibility(sasa, ["ALA", "ARG", "GLY"])
    assert rsa[0] == pytest.approx(64.5 / 129.0)
    assert rsa[1] == pytest.approx(137.0 / 274.0)
    assert rsa[2] == pytest.approx(0.0)


def test_an_unknown_residue_type_yields_nan_rather_than_a_guess():
    rsa = relative_accessibility(np.array([50.0, 50.0]), ["ALA", "MSE"])
    assert not math.isnan(float(rsa[0]))
    assert math.isnan(float(rsa[1]))


def test_shape_disagreement_is_rejected():
    with pytest.raises(ValueError, match="expected"):
        relative_accessibility(np.array([1.0, 2.0, 3.0]), ["ALA", "GLY"])


def test_surface_mask_splits_at_the_threshold():
    names = ["ALA"] * 3
    # 0.10, 0.15 and 0.20 of alanine's 129 square Angstroms.
    sasa = np.array([12.9, 19.35, 25.8])
    assert surface_mask(sasa, names, 0.15).tolist() == [False, True, True]


def test_surface_mask_keeps_unknown_residues():
    """Dropping residues we merely failed to look up would bias the evaluation set."""
    mask = surface_mask(np.array([0.0, 0.0]), ["MSE", "ALA"], 0.15)
    assert mask.tolist() == [True, False]


def test_surface_mask_is_stricter_than_the_release_s_own_mask():
    """The release's surface_mask is SASA > 0; this one is a real RSA cut."""
    sasa = np.array([0.0, 1.0, 40.0])
    names = ["ALA", "ALA", "ALA"]
    release_style = sasa > 0
    ours = surface_mask(sasa, names, SURFACE_RSA_THRESHOLD)
    assert release_style.tolist() == [False, True, True]
    assert ours.tolist() == [False, False, True]
    assert ours.sum() < release_style.sum()


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_a_threshold_outside_zero_to_one_is_rejected(bad):
    with pytest.raises(ValueError, match="fraction"):
        surface_mask(np.array([10.0]), ["ALA"], bad)


def test_a_zero_threshold_keeps_everything_with_any_exposure():
    sasa = np.array([0.0, 0.5, 100.0])
    assert surface_mask(sasa, ["ALA"] * 3, 0.0).tolist() == [True, True, True]
