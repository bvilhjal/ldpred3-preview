"""Fit summary statistics and compare scores with known target genetic values."""

import numpy as np
import pytest

from ldpred3 import run_ldpred3_prs
from ldpred3.bgen_io import write_bgen
from ldpred3.genotype_io import SampleTable, VariantTable, write_plink


def simulate_prs_dataset(tmp_path, n_train=4000, n_target=1500, m=600,
                         p_causal=0.1, h2=0.5, seed=0, bgen=False):
    """Make a train cohort (for GWAS) and a target cohort sharing variants.

    The target is PLINK ``target``; ``bgen=True`` also writes ``target.bgen``.
    """
    rng = np.random.default_rng(seed)
    af = rng.uniform(0.1, 0.9, m)

    def draw(n):
        return rng.binomial(2, af, size=(n, m)).astype(np.int8)

    G_tr, G_te = draw(n_train), draw(n_target)

    # True standardized effects on a sparse set of causal variants.
    causal = rng.random(m) < p_causal
    if not causal.any():
        causal[rng.integers(m)] = True
    beta = np.zeros(m)
    beta[causal] = rng.normal(0, np.sqrt(h2 / causal.sum()), causal.sum())

    def standardize(G):
        Z = G.astype(float)
        Z -= Z.mean(0); Z /= Z.std(0)
        return Z

    Ztr = standardize(G_tr)
    g_tr = Ztr @ beta
    y_tr = g_tr + rng.normal(0, np.sqrt(1 - g_tr.var()), n_train)

    # Marginal GWAS on the training cohort (per standardized variant).
    bhat = (Ztr.T @ y_tr) / n_train
    se = np.full(m, 1 / np.sqrt(n_train))

    # True target genetic value (for evaluation).
    g_te = standardize(G_te) @ beta

    # Variant + sample tables.
    a1 = np.array(["A"] * m, dtype=object)
    a2 = np.array(["G"] * m, dtype=object)
    variants = VariantTable(
        chrom=np.array(["1"] * m, dtype=object),
        id=np.array([f"rs{i}" for i in range(m)], dtype=object),
        cm=np.zeros(m), pos=np.arange(1, m + 1, dtype=np.int64) * 100,
        a1=a1, a2=a2)

    def samples(n, tag):
        return SampleTable(
            fid=np.array([f"{tag}{i}" for i in range(n)], dtype=object),
            iid=np.array([f"{tag}{i}" for i in range(n)], dtype=object),
            sex=np.ones(n, dtype=np.int64), pheno=np.full(n, np.nan))

    prefix = str(tmp_path / "target")
    smp = samples(n_target, "T")
    write_plink(prefix, G_te, variants, smp)
    if bgen:
        write_bgen(str(tmp_path / "target.bgen"), G_te, variants, smp)

    ss_path = str(tmp_path / "gwas.txt")
    with open(ss_path, "w") as fh:
        fh.write("SNP\tA1\tA2\tBETA\tSE\tN\n")
        for i in range(m):
            fh.write(f"rs{i}\tA\tG\t{bhat[i]:.6g}\t{se[i]:.6g}\t{n_train}\n")

    return prefix, ss_path, g_te


@pytest.mark.parametrize("fmt", ["plink", "bgen"])
def test_end_to_end_prs_predicts_genetic_value(tmp_path, fmt):
    prefix, ss_path, g_te = simulate_prs_dataset(tmp_path, seed=1, bgen=fmt == "bgen")
    target = prefix if fmt == "plink" else prefix + ".bgen"
    # Independent variants give the LD diagnostic no shared correlation signal.
    with pytest.warns(UserWarning, match="LD likelihood peaks at the upper grid boundary"):
        res = run_ldpred3_prs(ss_path, target, method="auto", block_size=200,
                              num_iter=150, burn_in=50, seed=1)

    assert res.scores.shape[0] == len(g_te)
    assert res.harmonize_log["n_matched"] == 600
    assert res.qc_log["ld_likelihood"]["applied_shrinkage"] == 0.
    # Squaring alone would let a complete effect-allele reversal pass.
    r = np.corrcoef(res.scores, g_te)[0, 1]
    assert r > np.sqrt(0.20), f"Correlation with true genetic value too low: {r:.3f}"
