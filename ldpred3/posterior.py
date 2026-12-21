"""Version 1 posterior scoring bundles; standalone NumPy + standard library.

Rows are joint effect draws, so LD-induced covariance survives transport.
Only exact zeros are omitted. Scores use frozen, centered dosage scaling;
empirical tails describe genetic scores, not disease probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

__all__ = ["PosteriorBundle", "PosteriorScores", "read_posterior_bundle",
           "write_posterior_bundle"]

_FORMAT = "ldpred3-posterior"
_VERSION = 1
_COLUMNS = ("id", "chrom", "pos", "effect_allele", "other_allele", "af", "sd", "weight")
_SCORE_ACCUMULATOR_BYTES = 32 << 20


def _decode_effect_block(arrays, encoding, d, lo, hi):
    """One float64 coefficient tile, shared by a bounded batch of samples."""
    if encoding == "dense":
        return np.asarray(arrays["effects"][:, lo:hi], dtype=float)
    block = np.zeros((d, hi - lo))
    # Python integer keys would widen every uint32 row on every tile.
    bounds = np.asarray((lo, hi), dtype=arrays["indices"].dtype)
    for row in range(d):
        begin, end = (int(x) for x in arrays["indptr"][row:row + 2])
        idx = arrays["indices"][begin:end]
        left, right = np.searchsorted(idx, bounds)
        block[row, idx[left:right] - lo] = arrays["values"][begin + left:begin + right]
    return block


def _hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_array(a):
    h = hashlib.sha256((a.dtype.str + str(a.shape)).encode("ascii"))
    # Writer arrays and NPZ-loaded arrays are contiguous; no dense expansion.
    h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.hexdigest()


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _text(values, name, m):
    a = np.asarray(values)
    if a.shape != (m,) or a.dtype.kind not in "USO":
        raise ValueError(f"{name} must contain {m} text values")
    if a.dtype.kind == "O" and any(not isinstance(x, str) for x in a):
        raise ValueError(f"{name} must contain text values")
    a = np.asarray(a, dtype=str)
    if np.any(np.char.strip(a) != a) or np.any(a == ""):
        raise ValueError(f"{name} contains empty or padded values")
    return a


def _validate(arrays, meta):
    if meta.get("format") != _FORMAT or type(meta.get("version")) is not int or meta["version"] != _VERSION:
        raise ValueError("unsupported posterior bundle format/version")
    m = _integer(meta.get("n_variants"), "n_variants", 1)
    d = _integer(meta.get("n_draws"), "n_draws", 2)
    if meta.get("genome_build") not in ("GRCh37", "GRCh38"):
        raise ValueError("genome_build must be GRCh37 or GRCh38")
    if meta.get("scale") != "frozen_centered_standardized_dosage" or meta.get("uncertainty") != "model_implied_uncalibrated":
        raise ValueError("unsupported scale or uncertainty interpretation")
    if meta.get("sd_source") not in ("empirical", "hwe"):
        raise ValueError("sd_source must be empirical or hwe")
    for name in ("id", "chrom", "effect_allele", "other_allele"):
        arrays[name] = _text(arrays[name], name, m)
    if len(np.unique(arrays["id"])) != m:
        raise ValueError("variant IDs must be unique")
    if np.any(arrays["effect_allele"] == arrays["other_allele"]):
        raise ValueError("effect and other alleles must differ")
    pos = arrays["pos"]
    if pos.shape != (m,) or pos.dtype.kind not in "iu" or np.any(pos <= 0):
        raise ValueError("pos must contain positive 1-based integer positions")
    for name in ("af", "sd", "weight"):
        a = arrays[name]
        if a.shape != (m,) or a.dtype.kind != "f" or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must contain {m} finite floats")
    if np.any((arrays["af"] < 0) | (arrays["af"] > 1)) or np.any(arrays["sd"] < 0):
        raise ValueError("af must be in [0,1] and sd non-negative")
    provenance = meta.get("provenance", {})
    for name in ("sampler", "sampler_version"):
        if not isinstance(provenance.get(name), str) or not provenance[name].strip():
            raise ValueError(f"provenance requires {name}")
    if provenance.get("auto_update") not in ("independent-gibbs", "legacy"):
        raise ValueError("posterior bundles require independent-gibbs or legacy; MLE paths are not posterior draws")
    _integer(provenance.get("seed"), "provenance seed")
    seeds = provenance.get("chain_seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("provenance requires chain_seeds")
    for seed in seeds:
        _integer(seed, "chain seed")
    for name in ("draw_chain", "draw_sweep"):
        a = arrays[name]
        if a.shape != (d,) or a.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain one integer per draw")
    if np.any(arrays["draw_chain"] < 0) or np.any(arrays["draw_chain"] >= len(seeds)) or np.any(arrays["draw_sweep"] < 1):
        raise ValueError("invalid draw chain or one-based sweep")
    if len(set(zip(arrays["draw_chain"].tolist(), arrays["draw_sweep"].tolist()))) != d:
        raise ValueError("duplicate chain/sweep draws")
    if meta.get("encoding") == "dense":
        x = arrays["effects"]
        if x.shape != (d, m) or x.dtype != np.dtype("<f4") or not np.all(np.isfinite(x)):
            raise ValueError("effects must be finite float32 draws by variants")
    elif meta.get("encoding") == "csr":
        ptr, idx, val = (arrays[k] for k in ("indptr", "indices", "values"))
        if ptr.dtype != np.dtype("<u8") or ptr.shape != (d + 1,) or ptr[0] != 0 or np.any(ptr[1:] < ptr[:-1]):
            raise ValueError("invalid CSR row pointers")
        if idx.dtype != np.dtype("<u4") or idx.ndim != 1 or val.shape != idx.shape or ptr[-1] != len(idx):
            raise ValueError("invalid CSR lengths or indices")
        if val.dtype != np.dtype("<f4") or not np.all(np.isfinite(val)) or np.any(val == 0) or np.any(idx >= m):
            raise ValueError("invalid CSR values or variant index")
        for lo, hi in zip(ptr[:-1], ptr[1:]):
            row = idx[int(lo):int(hi)]
            if np.any(row[1:] <= row[:-1]):
                raise ValueError("CSR indices must be strictly increasing within each draw")
    else:
        raise ValueError("unsupported posterior encoding")


def write_posterior_bundle(path, *, effect_draws, id, chrom, pos,
                           effect_allele, other_allele, af, sd, weight,
                           genome_build, sd_source, provenance,
                           draw_chain, draw_sweep, scoring_file=None,
                           encoding="auto"):
    """Atomically write an exact float32 draw bundle, with checked provenance.

    ``auto`` selects CSR only when its uncompressed payload is smaller.
    ``scoring_file`` optionally binds an accompanying weights/PGS file by SHA256.
    No score threshold, allele harmonization or uncertainty calibration is inferred.
    """
    if scoring_file is not None and Path(path).resolve() == Path(scoring_file).resolve():
        raise ValueError("bundle and scoring file must have different paths")
    draws = np.asarray(effect_draws)
    if draws.ndim != 2 or draws.dtype != np.float32 or not np.all(np.isfinite(draws)):
        raise ValueError("effect_draws must be finite float32 draws by variants")
    d, m = draws.shape
    if m > np.iinfo(np.uint32).max:
        raise ValueError("version 1 supports at most uint32 variant indices")
    counts = np.array([np.count_nonzero(row) for row in draws], dtype=np.uint64)
    sparse_bytes = 8 * int(counts.sum()) + 8 * (d + 1)
    if encoding == "auto":
        encoding = "csr" if sparse_bytes < draws.nbytes else "dense"
    arrays = {"id": np.asarray(id), "chrom": np.asarray(chrom), "pos": np.asarray(pos),
              "effect_allele": np.asarray(effect_allele), "other_allele": np.asarray(other_allele),
              "af": np.asarray(af, dtype="<f8"), "sd": np.asarray(sd, dtype="<f8"),
              "weight": np.asarray(weight, dtype="<f8"),
              "draw_chain": np.asarray(draw_chain), "draw_sweep": np.asarray(draw_sweep)}
    if encoding == "csr":
        ptr = np.concatenate((np.zeros(1, dtype="<u8"), counts.cumsum(dtype="<u8")))
        indices = np.empty(int(ptr[-1]), dtype="<u4")
        values = np.empty(int(ptr[-1]), dtype="<f4")
        for i, row in enumerate(draws):
            idx = np.flatnonzero(row)
            lo, hi = int(ptr[i]), int(ptr[i + 1])
            indices[lo:hi], values[lo:hi] = idx, row[idx]
        arrays.update(indptr=ptr, indices=indices, values=values)
    else:
        arrays["effects"] = np.ascontiguousarray(draws, dtype="<f4")
    meta = {"format": _FORMAT, "version": _VERSION, "encoding": encoding,
            "n_variants": m, "n_draws": d, "genome_build": genome_build,
            "sd_source": sd_source, "scale": "frozen_centered_standardized_dosage",
            "uncertainty": "model_implied_uncalibrated", "provenance": provenance}
    _validate(arrays, meta)
    if scoring_file is not None:
        meta["scoring_file"] = {"name": Path(scoring_file).name, "sha256": _hash_file(scoring_file)}
    arrays = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
    meta["sha256"] = {key: _hash_array(value) for key, value in arrays.items()}
    # No object arrays or pickle; JSON is the single metadata member.
    payload = np.array(json.dumps(meta, sort_keys=True, allow_nan=False))
    path = Path(path)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + "-", suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as f:
            # Level 1 keeps the exact NPY payload/checksums and standard NPZ
            # reader compatibility, without the default level-6 deflate cost.
            with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED,
                                 compresslevel=1, allowZip64=True) as archive:
                for key, value in {"metadata": payload, **arrays}.items():
                    with archive.open(key + ".npy", "w", force_zip64=True) as member:
                        np.lib.format.write_array(member, value, allow_pickle=False)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return meta


@dataclass(frozen=True)
class PosteriorScores:
    """PRS uses the fitted mean; PRS_MEAN uses the finite retained draw set."""
    PRS: np.ndarray
    PRS_MEAN: np.ndarray
    PRS_SD: np.ndarray
    thresholds: np.ndarray
    PROB_GT: np.ndarray
    uncertainty: str = "model_implied_uncalibrated"


@dataclass(frozen=True)
class PosteriorBundle:
    """Joint effect draws and frozen scaling for exact-order target scoring.

    Load a checked bundle with :func:`read_posterior_bundle`. The metadata
    describes the genome build and encoding of the read-only arrays.
    """

    metadata: dict
    arrays: dict

    def score(self, dosage, *, variant_id, effect_allele, other_allele,
              chrom, pos, genome_build, thresholds=(), sample_chunk=128,
              variant_chunk=1024):
        """Score exact-order, effect-allele dosages with bounded scratch.

        Require all identities, alleles and the build to agree exactly. Reorder
        and harmonize explicitly upstream. NaN or negative dosage is missing
        and mean-imputed; infinity or dosage above two is refused. Frozen SDs
        <=1e-12 contribute zero, matching LDpred3's frozen scoring convention.
        PROB_GT is the fraction of joint draws strictly above each threshold.
        """
        a, meta = self.arrays, self.metadata
        m, d = meta["n_variants"], meta["n_draws"]
        if genome_build != meta["genome_build"]:
            raise ValueError("target genome build differs from bundle")
        supplied = {"id": variant_id, "effect_allele": effect_allele,
                    "other_allele": other_allele, "chrom": chrom, "pos": pos}
        for name, values in supplied.items():
            if not np.array_equal(np.asarray(values), a[name]):
                raise ValueError(f"target {name} must match bundle order and alleles exactly")
        g = np.asarray(dosage)
        if g.ndim != 2 or g.shape[1] != m or g.dtype.kind not in "fiu":
            raise ValueError("dosage must be numeric samples by bundle variants")
        sample_chunk = _integer(sample_chunk, "sample_chunk", 1)
        variant_chunk = _integer(variant_chunk, "variant_chunk", 1)
        thresholds = np.asarray(thresholds, dtype=float)
        if thresholds.ndim == 0:
            thresholds = thresholds.reshape(1)
        if thresholds.ndim != 1 or not np.all(np.isfinite(thresholds)):
            raise ValueError("thresholds must be finite score values")
        n = g.shape[0]
        point, mean, sd = (np.empty(n) for _ in range(3))
        tails = np.empty((n, len(thresholds)))
        # Share each coefficient expansion across sample chunks. The scores
        # occupy at most 32 MiB (or one caller-requested larger sample chunk).
        # Inner GEMMs retain the original sample_chunk shape and variant
        # addition order, so the batching cannot alter any score bytes.
        batch = sample_chunk * max(1, _SCORE_ACCUMULATOR_BYTES // (8 * d * sample_chunk))
        for batch_start in range(0, n, batch):
            batch_stop = min(n, batch_start + batch)
            scores = np.zeros((batch_stop - batch_start, d))
            fitted = np.zeros(batch_stop - batch_start)
            for lo in range(0, m, variant_chunk):
                hi = min(m, lo + variant_chunk)
                block = _decode_effect_block(a, meta["encoding"], d, lo, hi)
                mu = 2 * a["af"][lo:hi]
                active = a["sd"][lo:hi] > 1e-12
                for start in range(batch_start, batch_stop, sample_chunk):
                    stop = min(batch_stop, start + sample_chunk)
                    local = slice(start - batch_start, stop - batch_start)
                    z = np.array(g[start:stop, lo:hi], dtype=float, copy=True)
                    if np.any(np.isinf(z)) or np.any(z > 2):
                        raise ValueError("dosage must be in [0,2], NaN or a negative missing sentinel")
                    np.copyto(z, mu, where=np.isnan(z) | (z < 0))
                    z -= mu
                    np.divide(z, a["sd"][lo:hi], out=z, where=active)
                    z[:, ~active] = 0
                    fitted[local] += z @ a["weight"][lo:hi]
                    scores[local] += z @ block.T
                # Drop the old tile before decoding the next. Splitting the
                # draw dimension instead can change BLAS rounding.
                del block
            for start in range(batch_start, batch_stop, sample_chunk):
                stop = min(batch_stop, start + sample_chunk)
                local = slice(start - batch_start, stop - batch_start)
                part = scores[local]
                point[start:stop] = fitted[local]
                mean[start:stop] = part.mean(axis=1)
                sd[start:stop] = part.std(axis=1, ddof=1)
                if not (np.all(np.isfinite(fitted[local])) and np.all(np.isfinite(part))
                        and np.all(np.isfinite(sd[start:stop]))):
                    raise FloatingPointError("posterior scoring overflowed; check effects and frozen scales")
                for j, threshold in enumerate(thresholds):
                    tails[start:stop, j] = np.mean(part > threshold, axis=1)
            del part, scores
        return PosteriorScores(point, mean, sd, thresholds.copy(), tails)


def read_posterior_bundle(path, *, scoring_file=None):
    """Load without pickle, check format/identities/payload hashes, then score."""
    with np.load(path, allow_pickle=False) as f:
        try:
            meta = json.loads(str(f["metadata"].item()))
            payload = set(_COLUMNS) | {"draw_chain", "draw_sweep"}
            payload |= {"effects"} if meta.get("encoding") == "dense" else {"indptr", "indices", "values"}
            if len(f.files) != len(set(f.files)) or set(f.files) != payload | {"metadata"}:
                raise ValueError("posterior bundle has missing or unexpected members")
            arrays = {key: f[key] for key in payload}
            if set(meta.get("sha256", {})) != payload:
                raise ValueError("posterior bundle lacks payload checksums")
            for key, value in arrays.items():
                if value.dtype.hasobject or _hash_array(value) != meta["sha256"][key]:
                    raise ValueError(f"posterior bundle checksum mismatch: {key}")
            _validate(arrays, meta)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("invalid posterior bundle metadata or arrays") from exc
    if scoring_file is not None:
        if meta.get("scoring_file", {}).get("sha256") != _hash_file(scoring_file):
            raise ValueError("scoring file does not match the posterior bundle")
    for value in arrays.values():
        value.flags.writeable = False
    return PosteriorBundle(meta, arrays)
