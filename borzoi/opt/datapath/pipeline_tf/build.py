#!/usr/bin/env python
"""Check the frozen entry script, or regenerate it with --write.

Build the pipeline_tf kit's entry script from upstream's file: calico/borzoi @5c93582
`borzoi_sad.py`, whose SHA-256 is checked. Each block is inserted next to a line that occurs exactly
once, and upstream's lines themselves are never edited, only added to.

Usage:
    python build.py [--write [--force]] [--stock-dir DIR]
"""

import argparse
import hashlib
import os
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
KIT_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
FROZEN = "optimized_scripts"
ENTRY = "borzoi_sad.py"
STOCK_COMMIT = "5c9358222b5026abb733ed5fb84f3f6c77239b37"
STOCK_ARCHIVE = os.path.join(KIT_ROOT, "stock", "borzoi-5c93582.tar.gz")
STOCK_MEMBER = "borzoi-5c93582/src/scripts/" + ENTRY
STOCK_SHA256 = "10c7016704d9972a225311ddda5b872ee585c76e1112f067a232a40ad5957911"

# Blocks to insert into upstream's script, in file order.
#
# Every block is bracketed `# ---- kit … ----` … `# ---- end kit … ----` in the entry script.
OWN_KITLIB = '''# ---- kit: load this script's own kitlib before BORZOI_OPT loads the installed one ----
# This file is from Borzoi's src/scripts/borzoi_sad.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): added this
# file's "kit" blocks, which speed up scoring, print warnings and save partial scores.
import os as _kit_os0, sys as _kit_sys0
_kit_sys0.path.insert(0, _kit_os0.path.dirname(_kit_os0.path.abspath(__file__)))
import kitlib as _kit_lib0
# ---- end kit ----
'''

KIT_IMPORT = '''# ---- pipeline_tf kit: every line above and below that is not marked "kit" is calico/borzoi @5c93582 verbatim.
# ---- build.py inserts the kit blocks. This one replaces the one-hot encoder and prints run statistics at exit ----
import atexit as _kit_atexit, json as _kit_json, os as _kit_os, sys as _kit_sys, time as _kit_time
_kit_sys.path.insert(0, _kit_os.path.dirname(_kit_os.path.abspath(__file__)))
from kitlib import onehot as _kit_onehot, sad_post as _kit_post
_KIT_STAMP = {"kit": "pipeline_tf.optimized_scripts", "script": _kit_os.path.basename(__file__), "onehot": _kit_onehot.install(), "t0": _kit_time.time()}
def _kit_dump():
    _KIT_STAMP["wall_main_s"] = _kit_time.time() - _KIT_STAMP["t0"]
    if _KIT_STAMP.get("post_obj") is not None:
        _KIT_STAMP["post"] = _KIT_STAMP.pop("post_obj").stamp()
    if _kit_os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print("KIT_STAMP " + _kit_json.dumps(_KIT_STAMP, sort_keys=True, default=str), flush=True)
    d = _kit_os.environ.get("KIT_STAMP_DIR")
    if d:
        _kit_json.dump(_KIT_STAMP, open(_kit_os.path.join(d, "kit_stamp.json"), "w"), indent=1, sort_keys=True, default=str)
    else:
        _kit_post.report_fallback(_KIT_STAMP)
_kit_atexit.register(_kit_dump)
# ---- end kit ----
'''

FORWARD_LEVER = '''    # ---- kit: use the faster forward call in kitlib/forward.py if KIT_FWD=1,
    # ---- and upstream's call if it is unset or 0 ----
    from kitlib import forward as _kit_forward
    seqnn_model, _KIT_STAMP["forward"] = _kit_forward.install(seqnn_model)
    # ---- end kit ----
'''

POST_SETUP = '''    # ---- kit: set up multithreaded post-processing. Unsupported options fall back to upstream's code below ----
    _KIT_POST = None
    if _kit_post.applies(options, sum_strand, sum_length):
        _kit_untr = None if options.no_untransform else (dataset.untransform_preds1 if options.untransform_old else dataset.untransform_preds)
        _kit_pool = _kit_post.pool_size()
        _KIT_POST = _kit_post.PipelinedChunkedPost(targets_df, strand_transform, options.sad_stats, _kit_untr, write_snp_len, _kit_pool["threads"], seq_len=targets_length,
                                                   whole=_kit_post.edited(_kit_untr))
        _KIT_STAMP["post_obj"] = _KIT_POST; _KIT_STAMP["pool"] = _kit_pool
        _kit_atexit.register(_KIT_POST.flush)   # save the last finished variant if the job stops early
    _KIT_STAMP["post_applies"] = _KIT_POST is not None
    # ---- end kit ----
'''

RESCUE = '''    # ---- kit: warn about output that is easy to misread, and save the scores so far on SIGTERM ----
    from kitlib import pitfalls as _kit_pitfalls
    _kit_pitfalls.check(options, seqnn_model, options.sad_stats, (*_kit_post.PER_COLUMN_STATS, "REF", "ALT"), sad_out)
    _kit_pitfalls.rescue_at_sigterm(sad_out)
    # ---- end kit ----
'''

POST_SUBMIT = '''        # ---- kit: post-process this variant in the background while the next one is predicted ----
        if _KIT_POST is not None and _KIT_POST.submit(ref_preds, alt_preds, sad_out, si):
            continue
        # ---- end kit ----
'''

POST_FLUSH = '''    # ---- kit: write any pending scores first, since the percentiles need all of them ----
    if _KIT_POST is not None:
        _KIT_POST.flush()
    # ---- end kit ----
'''

INSERTIONS = (
    ('after', 'from __future__ import print_function\n', OWN_KITLIB),
    ('after', 'from baskerville import vcf as bvcf\n', KIT_IMPORT),
    ('after', '    seqnn_model.build_ensemble(options.rc, options.shifts)\n', FORWARD_LEVER),
    ('after', '    genome_open = pysam.Fastafile(options.genome_fasta)\n', POST_SETUP),
    ('before', '    for si, snp in tqdm(enumerate(snps), total=len(snps)):\n', RESCUE),
    ('before', '        # untransform predictions\n', POST_SUBMIT),
    ('before', '    write_pct(sad_out, options.sad_stats)\n', POST_FLUSH),
)


def stock_source(stock_dir=None) -> str:
    """Return upstream's script from a checkout or the bundled archive, verifying its SHA-256."""
    if stock_dir:
        with open(os.path.join(stock_dir, ENTRY), "rb") as f:
            raw = f.read()
    else:
        with tarfile.open(STOCK_ARCHIVE) as tf:
            raw = tf.extractfile(STOCK_MEMBER).read()
    got = hashlib.sha256(raw).hexdigest()
    if got != STOCK_SHA256:
        raise SystemExit(
            f"the original {ENTRY} has sha256 {got}, expected {STOCK_SHA256} (calico/borzoi @{STOCK_COMMIT})"
        )
    return raw.decode()


def transform(src: str) -> str:
    """Apply every insertion, exiting if an anchor does not occur exactly once."""
    for where, anchor, block in INSERTIONS:
        n = src.count(anchor)
        if n != 1:
            raise SystemExit(f"{anchor.strip()!r} occurs {n} times in the original script (expected exactly 1)")
        src = src.replace(anchor, anchor + block if where == "after" else block + anchor, 1)
    return src


def render(stock_dir=None) -> str:
    return transform(stock_source(stock_dir))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate the optimized borzoi_sad.py from the original, or check that it is up to date."
    )
    ap.add_argument(
        "--stock-dir",
        default=None,
        help="src/scripts directory of a borzoi repository [Default: read the archive in stock/]",
    )
    ap.add_argument("--frozen", default=FROZEN)
    ap.add_argument("--write", action="store_true", help="Write the optimized borzoi_sad.py")
    ap.add_argument("--force", action="store_true", help="With --write, overwrite a file that differs")
    a = ap.parse_args(argv)
    out = render(a.stock_dir)
    path = os.path.join(HERE, a.frozen, ENTRY)
    have = None
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            have = f.read()
    if not a.write:
        same = have == out
        print(f"{path}: {'matches' if same else 'differs from'} the generated script ({len(INSERTIONS)} insertions)")
        return 0 if same else 1
    if have is not None and have != out and not a.force:
        raise SystemExit(f"{path} differs from the generated script. Use --force to overwrite it.")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    os.chmod(path, 0o755)
    print(f"Wrote {path} (original sha256 {STOCK_SHA256[:12]}…, {len(INSERTIONS)} insertions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
