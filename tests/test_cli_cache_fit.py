"""Fit from cached LD, save weights and score them on a separate command path."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from ldpred3 import cli, read_weights, run_ldpred3_prs, score_from_weights
from ldpred3.genotype_io import SampleTable, VariantTable, read_plink, write_plink
from ldpred3.ld import compute_ld_blocks, save_ld_blocks
from ldpred3.prs import allele_frequency


@pytest.fixture
def cache_inputs(tmp_path):
    rng = np.random.default_rng(41)
    dosage = rng.binomial(2, np.linspace(0.2, 0.45, 8), size=(64, 8)).astype(np.int8)
    dosage[0, 2] = -1
    variants = VariantTable(
        np.array(["1"] * 8), np.array([f"rs{i}" for i in range(8)]),
        np.zeros(8), np.arange(1, 9) * 100,
        np.array(["A"] * 8), np.array(["G"] * 8))
    samples = SampleTable(
        np.array([f"f{i}" for i in range(64)]),
        np.array([f"i{i}" for i in range(64)]), np.ones(64), np.full(64, np.nan))
    target = str(tmp_path / "target")
    write_plink(target, dosage, variants, samples)
    af = allele_frequency(dosage)
    cache = tmp_path / "reference.npz"
    save_ld_blocks(
        cache, compute_ld_blocks(dosage, chrom=variants.chrom, block_size=4),
        variants.id, mmap=True, reference_af=af, n_ref=64,
        counted_allele=variants.a1, other_allele=variants.a2,
        chrom=variants.chrom, pos=variants.pos)
    # Noncontiguous rows, one effect-allele flip, one coordinate-only match,
    # one rsID with unavailable coordinates, a low-N row, and an SD outlier.
    lines = ["SNP\tCHR\tBP\tA1\tA2\tBETA\tSE\tN\tEAF"]
    for j in (0, 2, 4, 5, 6, 7):
        snp = "old2" if j == 2 else f"rs{j}"
        chrom, pos = ("NA", "NA") if j == 5 else ("1", str((j + 1) * 100))
        flip = j == 4
        a1, a2 = ("G", "A") if flip else ("A", "G")
        beta = (-1 if flip else 1) * (j + 1) * 0.005
        se = 1.0 / np.sqrt(10000 * 2 * af[j] * (1 - af[j]))
        if j == 7:
            se *= 10
        n = 100 if j == 6 else 10000
        eaf = 1 - af[j] if flip else af[j]
        lines.append(f"{snp}\t{chrom}\t{pos}\t{a1}\t{a2}\t{beta}\t{se}\t{n}\t{eaf}")
    sumstats = tmp_path / "gwas.tsv"
    sumstats.write_text("\n".join(lines) + "\n")
    return sumstats, cache, target


def test_cache_only_cli_writes_weights_and_diagnostics(cache_inputs, tmp_path):
    sumstats, cache, target = cache_inputs
    weights = tmp_path / "weights.tsv"
    diagnostics = tmp_path / "fit.json"
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1"}
    command = [sys.executable, "-m", "ldpred3", "--sumstats", str(sumstats),
               "--ld-cache", str(cache), "--no-score", "--method", "inf",
               "--h2", "0.2", "--no-impute-n", "--no-gc-correct",
               "--save-weights", str(weights), "--diagnostics-out", str(diagnostics)]
    run = subprocess.run(command, env=env, text=True, capture_output=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "fit only" in run.stdout
    data = json.loads(diagnostics.read_text())
    assert data["n_scores"] == 0 and data["n_weights"] == 4
    saved = read_weights(weights)
    assert saved.has_scale and saved.sd_source == "hwe"
    assert "AF_REF" in weights.read_text().splitlines()[0]
    scored = score_from_weights(weights, target, scaling="target")
    assert len(scored.scores) == 64 and np.all(np.isfinite(scored.scores))
    with pytest.warns(RuntimeWarning, match="SD_SOURCE=hwe"):
        frozen = score_from_weights(weights, target)
    assert len(frozen.scores) == 64 and np.all(np.isfinite(frozen.scores))


def test_cache_only_cli_preflight(cache_inputs, capsys):
    sumstats, cache, _target = cache_inputs
    assert cli.main(["--sumstats", str(sumstats), "--ld-cache", str(cache),
                     "--dry-run"]) == 0
    assert "to the LD reference" in capsys.readouterr().out


def test_frozen_cache_weights_score_an_individual_consistently(cache_inputs, tmp_path):
    sumstats, cache, target = cache_inputs
    fit = run_ldpred3_prs(sumstats, ld_cache=cache, score=False, method="inf", h2=.2,
                         gc_correct=False, impute_n=False)
    weights = tmp_path / "portable.tsv"
    fit.write_weights(weights)
    genotype = read_plink(target)
    one = str(tmp_path / "one")
    samples = genotype.samples
    write_plink(one, genotype.dosage[:1], genotype.variants,
                SampleTable(samples.fid[:1], samples.iid[:1], samples.sex[:1], samples.pheno[:1]))
    with pytest.warns(RuntimeWarning, match="SD_SOURCE=hwe"):
        cohort = score_from_weights(weights, target)
    with pytest.warns(RuntimeWarning, match="SD_SOURCE=hwe"):
        individual = score_from_weights(weights, one)
    np.testing.assert_allclose(individual.scores, cohort.scores[:1], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="at least two"):
        score_from_weights(weights, one, scaling="target")
