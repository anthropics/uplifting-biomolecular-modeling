# From Borzoi's src/scripts/borzoi_sad.py (Copyright 2017 Calico LLC).
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): keeps only the
# statistics of write_snp_len, and skips work that the requested ones don't need.
"""Write Borzoi SNP statistics, computing only what the requested statistics need.

Follows `write_snp_len`, calico/borzoi @5c93582 borzoi_sad.py:408-523. Computes upstream's
statistics, expression for expression, so skipping unneeded intermediates does not change
any output.
"""

from __future__ import annotations

import numpy as np

WRITER = "exact"
# Same as sad_post.PER_COLUMN_STATS.
WRITER_STATS = (
    "SAD", "SADlog", "logSAD", "sqrtSAD", "SAX", "D1", "logD1", "sqrtD1", "D2", "logD2", "sqrtD2", "JS", "logJS",
)
TIER = "same results as the original, skipping steps that the requested statistics do not need"
_F16_LO, _F16_HI = np.finfo(np.float16).min, np.finfo(np.float16).max


def _clip16(x):
    return np.clip(x, _F16_LO, _F16_HI)


def write_snp_len_exact(ref_preds, alt_preds, sad_out, si, sad_stats):
    """Write the requested statistics for variant `si` into `sad_out`.

    Matches the statistics of upstream's write_snp_len, expression for expression. Keep
    `np.power(x, 2)`, not `**` or `np.square`, to stay bit-identical to upstream.
    """
    seq_length, num_targets = ref_preds.shape
    stats = set(sad_stats)
    need_log = bool(stats & {"logSAD", "logD1", "logD2", "logJS"})
    need_sqrt = bool(stats & {"sqrtSAD", "sqrtD1", "sqrtD2"})
    need_diff = bool(stats & {"SAX", "D1", "D2"})
    ref_preds_log = alt_preds_log = ref_preds_sqrt = alt_preds_sqrt = None
    if need_log:
        ref_preds_log = np.log2(ref_preds + 1)
        alt_preds_log = np.log2(alt_preds + 1)
    if need_sqrt:
        ref_preds_sqrt = np.sqrt(ref_preds)
        alt_preds_sqrt = np.sqrt(alt_preds)
    if stats & {"SAD", "SADlog"}:
        ref_preds_sum = ref_preds.sum(axis=0)
        alt_preds_sum = alt_preds.sum(axis=0)
    if "logSAD" in stats:
        ref_preds_log_sum = ref_preds_log.sum(axis=0)
        alt_preds_log_sum = alt_preds_log.sum(axis=0)
    if "sqrtSAD" in stats:
        ref_preds_sqrt_sum = ref_preds_sqrt.sum(axis=0)
        alt_preds_sqrt_sum = alt_preds_sqrt.sum(axis=0)
    if need_diff:
        altref_diff = alt_preds - ref_preds
    if stats & {"SAX", "D1"}:
        altref_adiff = np.abs(altref_diff)
    if stats & {"logD1", "logD2"}:
        altref_log_diff = alt_preds_log - ref_preds_log
    if "logD1" in stats:
        altref_log_adiff = np.abs(altref_log_diff)
    if stats & {"sqrtD1", "sqrtD2"}:
        altref_sqrt_diff = alt_preds_sqrt - ref_preds_sqrt
    if "sqrtD1" in stats:
        altref_sqrt_adiff = np.abs(altref_sqrt_diff)
    # compare reference to alternative via sum subtraction
    if "SAD" in stats:
        sad = alt_preds_sum - ref_preds_sum
        sad = _clip16(sad)
        sad_out["SAD"][si] = sad.astype("float16")
    if "SADlog" in stats:
        sad_log = np.log2(alt_preds_sum + 1) - np.log2(ref_preds_sum + 1)
        sad_log = _clip16(sad_log)
        sad_out["SADlog"][si] = sad_log.astype("float16")
    if "logSAD" in stats:
        log_sad = alt_preds_log_sum - ref_preds_log_sum
        log_sad = _clip16(log_sad)
        sad_out["logSAD"][si] = log_sad.astype("float16")
    if "sqrtSAD" in stats:
        sqrt_sad = alt_preds_sqrt_sum - ref_preds_sqrt_sum
        sqrt_sad = _clip16(sqrt_sad)
        sad_out["sqrtSAD"][si] = sqrt_sad.astype("float16")
    # compare reference to alternative via max subtraction
    if "SAX" in stats:
        max_i = np.argmax(altref_adiff, axis=0)
        sax = altref_diff[max_i, np.arange(num_targets)]
        sad_out["SAX"][si] = sax.astype("float16")
    # L1 norm of difference vector
    if "D1" in stats:
        sad_d1 = altref_adiff.sum(axis=0)
        sad_d1 = _clip16(sad_d1)
        sad_out["D1"][si] = sad_d1.astype("float16")
    if "logD1" in stats:
        log_d1 = altref_log_adiff.sum(axis=0)
        log_d1 = _clip16(log_d1)
        sad_out["logD1"][si] = log_d1.astype("float16")
    if "sqrtD1" in stats:
        sqrt_d1 = altref_sqrt_adiff.sum(axis=0)
        sqrt_d1 = _clip16(sqrt_d1)
        sad_out["sqrtD1"][si] = sqrt_d1.astype("float16")
    # L2 norm of difference vector
    if "D2" in stats:
        altref_diff2 = np.power(altref_diff, 2)
        sad_d2 = np.sqrt(altref_diff2.sum(axis=0))
        sad_d2 = _clip16(sad_d2)
        sad_out["D2"][si] = sad_d2.astype("float16")
    if "logD2" in stats:
        altref_log_diff2 = np.power(altref_log_diff, 2)
        log_d2 = np.sqrt(altref_log_diff2.sum(axis=0))
        log_d2 = _clip16(log_d2)
        sad_out["logD2"][si] = log_d2.astype("float16")
    if "sqrtD2" in stats:
        altref_sqrt_diff2 = np.power(altref_sqrt_diff, 2)
        sqrt_d2 = np.sqrt(altref_sqrt_diff2.sum(axis=0))
        sqrt_d2 = _clip16(sqrt_d2)
        sad_out["sqrtD2"][si] = sqrt_d2.astype("float16")
    if "JS" in stats:
        from scipy.special import rel_entr
        # normalized scores
        pseudocounts = np.percentile(ref_preds, 25, axis=0)
        ref_preds_norm = ref_preds + pseudocounts
        ref_preds_norm /= ref_preds_norm.sum(axis=0)
        alt_preds_norm = alt_preds + pseudocounts
        alt_preds_norm /= alt_preds_norm.sum(axis=0)
        # compare normalized JS
        ref_alt_entr = rel_entr(ref_preds_norm, alt_preds_norm).sum(axis=0)
        alt_ref_entr = rel_entr(alt_preds_norm, ref_preds_norm).sum(axis=0)
        js_dist = (ref_alt_entr + alt_ref_entr) / 2
        sad_out["JS"][si] = js_dist.astype("float16")
    if "logJS" in stats:
        from scipy.special import rel_entr
        # normalized scores
        pseudocounts = np.percentile(ref_preds_log, 25, axis=0)
        ref_preds_log_norm = ref_preds_log + pseudocounts
        ref_preds_log_norm /= ref_preds_log_norm.sum(axis=0)
        alt_preds_log_norm = alt_preds_log + pseudocounts
        alt_preds_log_norm /= alt_preds_log_norm.sum(axis=0)
        # compare normalized JS
        ref_alt_entr = rel_entr(ref_preds_log_norm, alt_preds_log_norm).sum(axis=0)
        alt_ref_entr = rel_entr(alt_preds_log_norm, ref_preds_log_norm).sum(axis=0)
        log_js_dist = (ref_alt_entr + alt_ref_entr) / 2
        sad_out["logJS"][si] = log_js_dist.astype("float16")


def make_writer(stock_write_snp_len):
    """Return a writer that falls back to upstream if any requested statistic is unsupported."""

    def writer(ref_preds, alt_preds, sad_out, si, sad_stats):
        if any(s not in WRITER_STATS for s in sad_stats):
            return stock_write_snp_len(ref_preds, alt_preds, sad_out, si, sad_stats)
        return write_snp_len_exact(ref_preds, alt_preds, sad_out, si, sad_stats)

    writer.stamp = {"writer": WRITER, "tier": TIER, "stats_implemented": WRITER_STATS}
    writer.__name__ = f"write_snp_len_{WRITER}"
    return writer


def line(stamp: dict) -> str:
    return f"statistics writer {stamp['writer']!r}: {stamp['tier']}"
