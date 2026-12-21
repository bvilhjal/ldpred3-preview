"""Per-variant terminal QC status behind ``--qc-out``.

The first stage that drops a parsed row sets its int8 code. The writer and
reason names live in :mod:`allelign.status`. Counts for the table itself are
in ``qc_log["qc_out"]["counts"]``. Parser exclusions appear separately in
``qc_log["sumstats_parse"]``.

Table 1. Corresponding counters when each check runs. Paths start at
``qc_log`` except for codes 8–13, which start at ``harmonize_log``.

    0  kept                    qc_out.counts.kept
    1  nonfinite               n_drop_nonfinite minus the count for code 2
    2  nonpositive_n           n_drop_nonpositive_n (see below)
    3  duplicate               n_drop_duplicate
    4  low_n                   n_drop_lowN
    5  low_maf                 n_drop_lowMAF
    6  low_info                n_drop_lowINFO
    7  chisq_outlier           n_drop_chisq_outlier
    8  unmatched               n_unmatched
    9  ambiguous_id            n_dropped_ambiguous_id
   10  ambiguous_alleles       n_dropped_ambiguous
   11  duplicate_match         n_dropped_duplicate
   12  allele_mismatch         n_dropped_mismatch
   13  nonfinite_beta_se       n_dropped_nonfinite
   14  absent_ld_cache         n_drop_absent_ld_cache
   15  ld_reference_intersect  n_drop_ld_reference_intersect
   16  af_diff                 af_concordance.n_drop_af_diff
   17  sd_low                  sd_consistency.n_drop_sd_low
   18  sd_high                 sd_consistency.n_drop_sd_high
   19  sd_untestable           sd_consistency.n_drop_nonfinite_or_mono
   20  dentist_outlier         dentist.n_drop_dentist
   21  reanchor_dropped        reanchor.n_rows minus reanchor.n_anchored

``n_drop_nonfinite`` counts codes 1 and 2 together. A finite, nonpositive N
also increments ``n_drop_nonpositive_n``, even if invalid beta or SE takes
precedence and the row receives code 1. Use the table counts for disjoint
totals.
"""
from __future__ import annotations

from allelign.status import (                                      # noqa: F401
    ABSENT_LD_CACHE,
    AF_DIFF,
    LD_INCONSISTENT as DENTIST_OUTLIER,
    LD_REFERENCE_INTERSECT,
    QC_REASON_NAMES,
    REANCHOR_DROPPED,
    status_counts as qc_status_counts,
    write_status_table as write_qc_status_table,
)

__all__ = ["QC_REASON_NAMES", "write_qc_status_table", "qc_status_counts"]
