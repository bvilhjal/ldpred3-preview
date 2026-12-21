"""Saved weights retain their score scale through shared allele alignment."""

import numpy as np
import pytest

from ldpred3 import score_from_weights
from ldpred3.bgen_io import write_bgen
from ldpred3.genotype_io import SampleTable, VariantTable, write_plink
from ldpred3.weights import write_weights


@pytest.fixture(params=["plink", "bgen"])
def target(tmp_path, request):
    prefix = str(tmp_path / ("target.bgen" if request.param == "bgen" else "target"))
    variants = VariantTable(
        chrom=np.array(["1", "1"]), id=np.array(["rs1", "rs2"]),
        cm=np.zeros(2), pos=np.array([100, 200]),
        a1=np.array(["A", "C"]), a2=np.array(["G", "T"]))
    samples = SampleTable(fid=np.array(["f1", "f2", "f3"]),
                          iid=np.array(["i1", "i2", "i3"]),
                          sex=np.ones(3, dtype=int), pheno=np.full(3, np.nan))
    writer = write_bgen if request.param == "bgen" else write_plink
    writer(prefix, np.array([[0, 0], [1, -1], [2, 2]], dtype=np.int8),
           variants, samples)
    return prefix


@pytest.mark.parametrize("weights", [[.8, -.4, .6], [0., 0., 0.]])
def test_frozen_score_preserves_positional_swap_missingness_and_mass(
        target, tmp_path, weights):
    path = tmp_path / "weights.tsv"
    # The first row matches by position and counts the opposite allele.
    write_weights(path, id=["different_id", "rs2", "absent"],
                  chrom=["1", "1", "2"], pos=[100, 200, 900],
                  effect_allele=["G", "C", "A"], other_allele=["A", "T", "G"],
                  weight=weights, af=[.8, .3, .4], sd=[.5, .7, 1.],
                  sd_source="empirical")
    if np.any(weights):
        result = score_from_weights(path, target)
    else:
        with pytest.warns(RuntimeWarning, match="all weights are zero"):
            result = score_from_weights(path, target)
    expected = ((np.array([0., 1., 2.]) - .4) / .5 * -weights[0]
                + (np.array([0., .6, 2.]) - .6) / .7 * weights[1])
    np.testing.assert_allclose(result.scores, expected, atol=1e-12)
    assert (result.n_weights, result.n_matched) == (3, 2)
    mass = np.dot(weights, weights)
    if mass:
        assert result.weight_mass_matched == pytest.approx(np.dot(weights[:2], weights[:2]) / mass)
    else:
        assert np.isnan(result.weight_mass_matched)


def test_unmatched_weights_keep_coordinate_diagnosis(target, tmp_path):
    path = tmp_path / "absent.tsv"
    write_weights(path, id=["absent"], chrom=["20"], pos=[999],
                  effect_allele=["A"], other_allele=["G"], weight=[1.],
                  af=[.3], sd=[.7], sd_source="empirical")
    with pytest.raises(ValueError, match="no weights matched.*Diagnosis:.*different variant sets"):
        score_from_weights(path, target)
