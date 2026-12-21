"""Small result containers shared by the Python pipeline and CLI."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

__all__ = ["PRSResult", "RunReport"]


def _json_ready(value):
    """Copy nested report values into strict-JSON scalar containers."""
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@dataclass(frozen=True)
class RunReport:
    """Structured, JSON-ready account of one fitted pipeline run."""

    method: str
    harmonization: dict
    qc: dict
    inference: dict = None
    enrichment: dict = None
    enrichment_sd: dict = None
    funct_rhat: dict = None
    rng_seed: int = None

    def to_dict(self):
        """Return the stable report schema used by diagnostics writers."""
        return _json_ready({
            "method": self.method,
            "harmonize_log": self.harmonization,
            "qc_log": self.qc,
            "inference": self.inference,
            "enrichment": self.enrichment,
            "enrichment_sd": self.enrichment_sd,
            "funct_rhat": self.funct_rhat,
            "rng_seed": self.rng_seed,
        })


def _check_export_genome_build(qc_log, genome_build, *, label):
    """Normalize an export build and refuse a bound-cache disagreement.

    Only a bound (non-stale) reference identity is authoritative. An
    unchecked or stale record cannot prove the coordinates' build, so it
    does not block an explicitly declared export build.
    """
    from .reference_identity import normalize_build

    declared = normalize_build(genome_build, name=f"{label} genome build")
    identity = (qc_log or {}).get("reference_identity") or {}
    recorded = identity.get("genome_build")
    if identity.get("status") == "bound" and recorded is not None:
        recorded = normalize_build(recorded, name="recorded genome build")
        if declared != recorded:
            raise ValueError(
                f"{label} genome build differs from the bound LD-cache "
                f"identity ({declared} != {recorded})")
    return declared


@dataclass
class PRSResult:
    """Scores, fitted weights, and the report for one PRS run."""

    scores: np.ndarray          # (n_target,) PRS; None when score=False
    sample_fid: np.ndarray
    sample_iid: np.ndarray
    beta_adjusted: np.ndarray   # (n_matched,) standardized LDpred3 weights
    var_index: np.ndarray       # genotype columns the weights apply to
    report: RunReport
    variant_id: np.ndarray = None     # IDs of the scored variants (weight order)
    effect_allele: np.ndarray = None  # allele each weight counts (genotype A1)
    other_allele: np.ndarray = None
    chrom: np.ndarray = None
    pos: np.ndarray = None
    af: np.ndarray = None       # A1 frequency for frozen scaling (fit cohort, or LD reference)
    sd: np.ndarray = None       # A1 dosage SD for frozen scaling (see sd_source)
    sd_source: str = "empirical"  # or "hwe": sqrt(2 af (1 - af)) from the LD reference
    #: Per-individual SD of the PRS across the retained effect draws
    #: (``keep_draws > 0`` fits), on the reported PRS scale. Its posterior
    #: interpretation depends on the update, LD and settings; no interval
    #: calibration is established. See ``docs/posterior-bundle.md``.
    prs_sd: np.ndarray = None
    #: The retained effect draws themselves (float32,
    #: ``(n_draws, n_variants)``, standardized-effect space), or None when
    #: ``keep_draws=0``. Their provenance lives in
    #: ``report.inference["draws"]``; interpretation follows ``prs_sd``.
    effect_draws: np.ndarray = None
    #: ``impute_missing`` fits only: True where the variant had no usable
    #: GWAS statistic and its marginal effect was imputed from LD, and each
    #: variant's imputation quality (1 where observed). None otherwise.
    imputed: np.ndarray = None
    imp_r2: np.ndarray = None
    #: Completed high-G grid fits, keyed by absolute shrinkage fraction.
    #: Each vector uses beta_adjusted's variant order and standardized scale.
    sensitivity_weights: dict[float, np.ndarray] | None = None

    @property
    def harmonize_log(self):
        """Harmonisation log; alias of ``report.harmonization``."""
        return self.report.harmonization

    @property
    def qc_log(self):
        """QC and fit log; alias of ``report.qc``."""
        return self.report.qc

    @property
    def inference(self):
        """Multi-chain ``infer=True`` summary (``report.inference``), else None."""
        return self.report.inference

    @property
    def enrichment(self):
        """Funct inclusion-map coefficients (``report.enrichment``), else None."""
        return self.report.enrichment

    @property
    def enrichment_sd(self):
        """Their retained-draw SD for probit funct fits, else None."""
        return self.report.enrichment_sd

    @property
    def funct_rhat(self):
        """Multi-chain funct PIP split-Rhat summary, else None."""
        return self.report.funct_rhat

    def write_weights(self, path):
        """Write the fitted weights as a table :func:`score_from_weights` scores without refitting.

        Columns: ``ID CHR POS A1 A2 WEIGHT`` where ``A1`` is the allele the
        weight counts and ``WEIGHT`` is the standardized LDpred3 effect. When the
        fit-cohort allele frequency / dosage SD are known, three more columns
        ``AF_REF SD_REF SD_SOURCE`` are appended so ``scaling="frozen"`` reapplies
        the *same* standardization to another cohort. A ``score=False`` fit,
        with or without a target, uses LD-reference frequencies and HWE dosage
        SD, labelled ``SD_SOURCE=hwe``, when reference frequencies are available.
        """
        from .weights import write_weights
        return write_weights(
            path, id=self.variant_id, chrom=self.chrom, pos=self.pos,
            effect_allele=self.effect_allele, other_allele=self.other_allele,
            weight=self.beta_adjusted, af=self.af, sd=self.sd,
            sd_source=self.sd_source)

    def write_imputed(self, path):
        """Write the imputed variants of an ``impute_missing`` fit; returns ``path``.

        Tab-separated ``ID CHR POS A1 A2 IMP_R2 WEIGHT``, one row per variant
        whose marginal effect was imputed, in weight order. WEIGHT is the
        fitted standardized PRS weight. IMP_R2 is the reference tagging score.
        """
        if self.imputed is None:
            raise ValueError(
                "this fit did not impute summary statistics "
                "(impute_missing=True)")
        from allelign._common import atomic_text
        rows = np.flatnonzero(self.imputed)
        with atomic_text(path) as handle:
            handle.write("ID\tCHR\tPOS\tA1\tA2\tIMP_R2\tWEIGHT\n")
            for i in rows:
                handle.write(
                    f"{self.variant_id[i]}\t{self.chrom[i]}\t{self.pos[i]}\t"
                    f"{self.effect_allele[i]}\t{self.other_allele[i]}\t"
                    f"{self.imp_r2[i]:.6g}\t{self.beta_adjusted[i]:.10g}\n")
        return path

    def write_pgs_scoring_file(self, path, *, genome_build, pgs_id=None,
                               trait_reported=None):
        """Write the fitted weights as a PGS Catalog scoring file.

        ``effect_weight = WEIGHT / SD_REF`` on the raw allele-count scale, so
        plink2 ``--score``, pgsc_calc or multipgs can score any cohort with it;
        the raw-dosage score equals this fit's frozen score up to one constant
        (see :func:`ldpred3.weights.write_pgs_scoring_file`). ``genome_build``
        declares the coordinates for the file header (``"GRCh37"`` or
        ``"GRCh38"``); this export requires an explicit declaration even if
        the fit has LD-reference build metadata, and refuses a declaration
        that disagrees with a bound LD-cache identity. Requires the scale
        columns, i.e. a fit that scored a target or had LD-reference allele
        frequencies.
        """
        from .weights import WeightsTable, write_pgs_scoring_file
        genome_build = _check_export_genome_build(
            self.qc_log, genome_build, label="PGS scoring-file")
        if self.af is None or self.sd is None:
            raise ValueError(
                "this fit has no AF_REF/SD_REF (score=False without "
                "LD-reference allele frequencies), so there is no SD to "
                "divide the weights by; a PGS Catalog export needs one")
        wt = WeightsTable(
            id=self.variant_id, chrom=self.chrom, pos=self.pos,
            a1=self.effect_allele, a2=self.other_allele,
            weight=self.beta_adjusted, af_ref=self.af, sd_ref=self.sd,
            sd_source=self.sd_source)
        return write_pgs_scoring_file(
            path, wt, genome_build=genome_build, pgs_id=pgs_id,
            trait_reported=trait_reported)

    def write_posterior_bundle(self, path, *, genome_build, scoring_file=None,
                               encoding="auto"):
        """Export retained joint draws with frozen scale and sampler provenance.

        Requires ``infer=True, keep_draws>=2``, known AF/SD, and row-level
        provenance from the fit. ``scoring_file`` optionally binds a weights
        or PGS file by checksum. See ``docs/posterior-bundle.md``.
        """
        from .posterior import write_posterior_bundle
        if self.effect_draws is None or len(self.effect_draws) < 2:
            raise ValueError("posterior export requires infer=True and keep_draws>=2")
        if self.af is None or self.sd is None:
            raise ValueError("posterior export requires frozen AF/SD from target or LD reference")
        genome_build = _check_export_genome_build(
            self.qc_log, genome_build, label="export")
        inf = self.inference or {}
        draws, sampling, update = (inf.get(k) or {} for k in ("draws", "sampling", "auto_update"))
        if not all(k in draws for k in ("chain_index", "sweep")):
            raise ValueError("fit lacks per-draw provenance; refit with the current sampler")
        provenance = {k: sampling.get(k) for k in ("sampler", "sampler_version", "seed", "chain_seeds")}
        provenance.update(
            auto_update=update.get("method"),
            model={k: v for k, v in update.items() if k != "chains"},
            sampling=sampling, chain_filter=inf.get("chain_filter"),
            mixing=inf.get("mixing"), ld_validity=inf.get("ld_validity"),
            finite_reference=inf.get("finite_reference"),
            reference_identity=self.qc_log.get("reference_identity"),
            numerical_policy=self.qc_log.get("numerical_policy"),
            harmonization=self.harmonize_log)
        if "imputation" in inf:
            provenance["imputation"] = inf["imputation"]
        return write_posterior_bundle(
            path, effect_draws=self.effect_draws, id=self.variant_id,
            chrom=self.chrom, pos=self.pos, effect_allele=self.effect_allele,
            other_allele=self.other_allele, af=self.af, sd=self.sd,
            weight=self.beta_adjusted, genome_build=genome_build,
            sd_source=self.sd_source, provenance=_json_ready(provenance),
            draw_chain=draws["chain_index"], draw_sweep=draws["sweep"],
            scoring_file=scoring_file, encoding=encoding)

    def standardize(self, *, ref_mean=None, ref_sd=None):
        """Put the PRS on an interpretable scale: ``(z, percentile)``.

        Calls :func:`ldpred3.scale.standardize_prs`; pass ``ref_mean``/``ref_sd``
        to put z-scores on a reference cohort's scale. Percentiles always rank
        the supplied scores within their own cohort.
        """
        if self.scores is None:
            raise ValueError(
                "this fit was created with score=False and has no PRS to "
                "standardize")
        from .scale import standardize_prs
        return standardize_prs(self.scores, ref_mean=ref_mean, ref_sd=ref_sd)

    def __repr__(self):
        nm = self.harmonize_log.get("n_matched", len(self.beta_adjusted))
        inf = ""
        if self.inference is not None:
            i = self.inference
            r2 = ("not requested" if not i.get("r2_requested", True) else
                  "unavailable" if i["r2_est"] is None else f"{i['r2_est']:.3f}")
            inf = (f", h2={i['h2_est']:.3f}, p={i['p_est']:.4g}, "
                   f"r2={r2}")
        if self.enrichment:
            top = max(self.enrichment.items(), key=lambda kv: abs(kv[1]))
            inf += f", top_annot={top[0]}={top[1]:+.2f}"
        scored = self.scores is not None
        return (f"PRSResult(n_samples={len(self.sample_iid)}, "
                f"n_variants={nm}, scored={scored}{inf})")
