"""Summary-statistics reader — provided by allelign.

Parsing, aliases, formats and the scalar-N anchor live in
:mod:`allelign.sumstats`. Only the per-run sample-size report written into
``qc_log`` is defined here.
"""

from __future__ import annotations

import warnings

import numpy as np

from allelign.sumstats import (                                  # noqa: F401
    COLUMN_ALIASES,
    ColumnMappingError,
    Sumstats,
    _n_eff_scalar_value,
    anchor_n_eff as _rescale_or_constant_n,
    detect_columns,
    read_sumstats,
    rescale_n_eff,
)

__all__ = ["Sumstats", "read_sumstats", "detect_columns", "rescale_n_eff",
           "COLUMN_ALIASES"]

#: Backwards-compatible spelling; ``COLUMN_ALIASES`` is canonical.
_ALIASES = COLUMN_ALIASES


def _sample_size_columns(columns, name):
    """Make integer column selections distinct from allelign's scalar counts."""
    out = dict(columns or {})
    for field in ("n_eff", "n_cases", "n_controls"):
        column = out.get(field)
        if column is None or isinstance(column, str):
            continue
        is_bool = isinstance(column, (bool, np.bool_))
        if is_bool or not isinstance(column, (int, np.integer)) or column < 0:
            kind = "not boolean" if is_bool else "got"
            raise ValueError(f"{name}[{field!r}] must be a column name or a "
                             f"zero-based integer index, {kind} {column!r}")
        out[field] = str(int(column))
    return out


def _has_file_n_eff(mapping):
    """Whether the reader can obtain N from a column or a count pair."""
    return "n_eff" in mapping or {"n_cases", "n_controls"} <= mapping.keys()


def _n_eff_source_columns(ss, mapping):
    """The columns the reader actually chose, before any scalar anchor."""
    source = (ss.parse_log or {}).get("n_eff_source")
    fields = (("n_cases", "n_controls") if source == "case_control" else
              () if source in ("scalar", "missing") else ("n_eff",))
    return {field: mapping[field] for field in fields if field in mapping}


def _n_eff_rescale_message(record):
    """User-facing description of an ``n_eff_rescale`` record, or ``None``.

    A record that merely reports a constant scalar needs no sentence of its
    own -- nothing was rescaled or refused.
    """
    if not isinstance(record, dict):
        return None
    if record.get("upward_scaling_refused"):
        return (
            f"supplied n_eff={record['target_effective_n']:g} exceeds the "
            f"per-variant N median {record['source_median']:g}; the column "
            "is kept unchanged (upward rescale refused)")
    if (record.get("applied")
            and record.get("method") == "downward median rescale"):
        return (
            "per-variant N column rescaled by factor "
            f"{record['factor']:g} so its median anchors at the supplied "
            f"n_eff={record['target_effective_n']:g}")
    return None


def _warn_n_eff_rescale(record, *, stacklevel=3):
    """Warn when a scalar-N rescale changed -- or refused to change -- N."""
    message = _n_eff_rescale_message(record)
    if message is not None:
        warnings.warn(message, UserWarning, stacklevel=stacklevel)


def _n_eff_distribution(values):
    """``(n_total, n_usable, stats)`` over the finite, positive entries."""
    n = np.asarray(values, dtype=float)
    usable = n[np.isfinite(n) & (n > 0)]
    if len(usable):
        stats = {"median": float(np.median(usable)),
                 "mean": float(usable.mean()),
                 "min": float(usable.min()),
                 "max": float(usable.max())}
    else:
        stats = {"median": None, "mean": None, "min": None, "max": None}
    return int(len(n)), int(len(usable)), stats


def _n_eff_offered_stats(values, n_total):
    """Per-variant N the file offered, before any in-place rescale.

    ``values=None`` means no N column was read: the usable count is 0, while
    ``n_total`` is still the row count. A scalar forced at read time is not
    something the file offered.
    """
    if values is None:
        return {"n_usable": 0, "n_total": int(n_total), "median": None}
    _, n_usable, stats = _n_eff_distribution(values)
    return {"n_usable": n_usable, "n_total": int(n_total),
            "median": stats["median"]}


def _n_eff_fitted_stats(values):
    """The ``fitted`` sub-record: the N distribution the fit consumed."""
    n_variants, n_usable, stats = _n_eff_distribution(values)
    return {"n_variants": n_variants, "n_usable": n_usable, **stats}


def _n_eff_report_block(*, file_column=None, file_columns=None, offered=None,
                        supplied_scalar=None, transform=None,
                        impute_n=None, fitted_n=None):
    """Compose a per-run ``qc_log["n_eff"]`` report block (JSON-safe).

    One record carries the whole sample-size story: the source columns the
    input offered (``file_columns``, or ``file_column`` for direct N, plus the
    pre-transform counts/median from :func:`_n_eff_offered_stats`), the scalar the caller supplied,
    the transform that ran (the ``n_eff_rescale`` record, shared rather
    than reshaped), the ``qc_log["impute_n"]`` record once it exists, and
    the fitted N distribution from :func:`_n_eff_fitted_stats` (or
    ``None`` until the fitted panel exists).
    """
    offered = offered or {}
    return {
        "file_column": file_column,
        "file_columns": (dict(file_columns) if file_columns is not None else
                         {"n_eff": file_column} if file_column is not None else {}),
        "file_n_usable": int(offered.get("n_usable") or 0),
        "file_n_total": int(offered.get("n_total") or 0),
        "file_median": offered.get("median"),
        "supplied_scalar": supplied_scalar,
        "transform": transform,
        "impute_n": impute_n,
        "fitted": (None if fitted_n is None
                   else _n_eff_fitted_stats(fitted_n)),
    }
