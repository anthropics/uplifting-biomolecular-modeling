# cueq_cache/ — the kit's cuEquivariance TriMul autotune cache (lever `cueq_tuned_tiles`)

`env.sh` points `CUEQ_TRITON_CACHE_DIR` at this directory in every kit mode. cuEquivariance's Triton triangle-multiplication kernel
(cuequivariance_ops 0.11) reads the tile tables here.
Each table is a pure lookup of tile shapes per GEMM key: the same kernel with the same per-element arithmetic
(`CUEQ_TRITON_TUNING` stays unset in every mode, so nothing is tuned or written at run time, and a key absent from the table runs the kernel's
built-in default tiles); the lookup was tested bitwise against the default tiles.

Shipped here — **kit-generated data** only, in the library's cache-file format: `*.9.0.json` (compute capability 9.0: H100 / H200) and
`*.10.0.json` (compute capability 10.0: B200). Both tables were produced by running this kit's own protenix-v2
workloads through the library's autotuner (`CUEQ_TRITON_TUNING`)
on cards of that compute capability, for the large-M TriMul shapes where the tile choice matters: the 9.0 table holds four entries
(M = 262,144 and 40,448 rows × N 512 · K 256 and N 256 · K 256), the 10.0 table six (M = 262,144, 126,976 and 34,304 rows × the same two
N · K pairs); every other shape runs the kernel's built-in default tiles. The first 9.0 entry has since been given another entry's tiles, so its `time` is out of date.
`opt/protenix_opt/tests/test_cueq_tiles.py` checks EVERY `*.json` here against the installed wheel's packaged table of the
same name whenever `cuequivariance_ops` is importable (no entry may carry a packaged entry's measured time).

Regenerating or extending a table: run the model on the target card with `CUEQ_TRITON_TUNING=ONDEMAND` (or `AOT`) and
`CUEQ_TRITON_IGNORE_EXISTING_CACHE=1`; the library writes `<kernel>.<cc>.json` here. Cover every shape you run,
and never commit a file written without `CUEQ_TRITON_IGNORE_EXISTING_CACHE=1` — it would include entries that come with cuEquivariance.
