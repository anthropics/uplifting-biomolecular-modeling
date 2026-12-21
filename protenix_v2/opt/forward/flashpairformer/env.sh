# Environment settings for FlashPairformer, sourced by protenix_opt. ARM=E (default) is exact, and
# ARM=T allows small numerical differences.
export FPF_HOME="${FPF_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)}"
_fpf_arm="${ARM:-E}"
_fpf_add=$FPF_HOME/levers_addon/extra_speedups
export LAYERNORM_TYPE=${LAYERNORM_TYPE:-fast_layernorm}
# src goes first so its sitecustomize applies the optimizations.
export PYTHONPATH=$FPF_HOME/src:$FPF_HOME/third_party:$_fpf_add${PYTHONPATH:+:$PYTHONPATH}:$FPF_HOME/third_party/blockfuse_addon
export CUEQ_TRITON_CACHE_DIR=$_fpf_add/cueq_cache PTX_TEMPL_DEDUPE=1
export PTX_T1_TRANS=fused PTX_NOMASK=1 PTX_BLK=2 PTX_PWA_ZCACHE=1 PTX_BLK_CHUNKED=${PTX_BLK_CHUNKED:-1}
export PTX_TRANSITION="${PTX_TRANSITION:-$([ "$_fpf_arm" = "T" ] && echo fast || echo exact)}"
unset PTX_BLK_ATT FPF_OPS PTX_TRIMUL
if [ "$_fpf_arm" = "T" ]; then
  [ "$PTX_BLK_CHUNKED" = "1" ] && export PTX_BLK_CHUNKED=k2b
  export PTX_BLK_ATT=k2b PTX_T_MIN_TOKENS=${PTX_T_MIN_TOKENS:-300}
  case "${PTX_T_ATT:-k2b}" in
    k2b) : ;;
    fast|big) export PTX_BLK_ATT=ptx_native_core:attn PTX_BLK_ATT_PROVIDER_MIN_TOKENS=0 ;;
    *) echo "[FPF env.sh] Invalid PTX_T_ATT=${PTX_T_ATT}, expected fast, big or k2b." >&2; return 2 2>/dev/null || exit 2 ;;
  esac
  export FPF_SMALLN=1 FPF_SMALLN_TRIMUL_EXACT_BELOW=$PTX_T_MIN_TOKENS FPF_SMALLN_K2B_MIN_TOKENS=$PTX_T_MIN_TOKENS
  export PTX_TRIMUL=tier FPF_SMALLN_TRIMUL_EXACT_FN=ptx_trimul_routes:trimul_exact_c256 FPF_SMALLN_TRIMUL_FAST_FN=ptx_trimul_routes:trimul_c256
  export FPF_OPS="trimul_out=fpf_smalln:trimul_c256,trimul_in=fpf_smalln:trimul_c256"
fi
export PTX_KEEP_POOL=1  # Skip upstream's empty_cache() calls during the forward pass.
export PTX_SUMMARY_HOST=1  # Reduce GPU syncs when computing the confidence summary.
if [ "${DEADSKIP:-1}" != "0" ]; then export PTX_DEADSKIP=$FPF_HOME/src/deadskip_manifest.json; else unset PTX_DEADSKIP; fi
# Write the optimization report to the user's cache directory by default.
export PTX_LEVER_REPORT=${PTX_LEVER_REPORT:-${XDG_CACHE_HOME:-$HOME/.cache}/protenix_v2_opt/fpf_lever_report.jsonl}

# PTX_MK_PF=F1|F1E|F1S fuses LayerNorm into the triangle-attention prologue (F1). It is exact with
# Triton 3.7 on cc 9.0 and 10.0. Exactness needs Welford arithmetic.
# With Triton 3.3 on cc 9.0, F1 uses an inexact two-pass LayerNorm
# for the ending node and honors PTX_T_MIN_TOKENS. See opt_core's kernels/fpf_mkpf.
#
# PTX_SM100F_GUARD=0 disables an exactness guard for cu13 cuEquivariance on cc 10.x.
if [ "$_fpf_arm" = "E" ]; then
  export PTX_TRIMUL=exact FPF_OPS="trimul_out=ptx_trimul_routes:trimul_out,trimul_in=ptx_trimul_routes:trimul_in"
fi
if [ "${PTX_BLK_GRAPH:-1}" != "0" ]; then export PTX_BLK_GRAPH=1; else unset PTX_BLK_GRAPH; fi
export PTX_BLK_GRAPH_MAX=${PTX_BLK_GRAPH_MAX:-auto}
export PTX_SAMPLER_GRAPH=${PTX_SAMPLER_GRAPH:-1} PTX_SAMPLER_HOIST=${PTX_SAMPLER_HOIST:-1} PTX_SAMPLER_GRAPH_MAXTOK=${PTX_SAMPLER_GRAPH_MAXTOK:-995} PTX_SAMPLER_PREP=${PTX_SAMPLER_PREP:-1} PTX_SAMPLER_REACH=${PTX_SAMPLER_REACH:-1}
[ "$PTX_SAMPLER_GRAPH" = "0" ] && unset PTX_SAMPLER_GRAPH PTX_SAMPLER_HOIST PTX_SAMPLER_PREP PTX_SAMPLER_REACH
[ "${PTX_SAMPLER_PREP:-0}" = "1" ] || unset PTX_SAMPLER_REACH  # PTX_SAMPLER_REACH requires PTX_SAMPLER_PREP=1.
# Keep one sampler graph, since replaying an older one after other captures can fail.
export INFOPT_GRAPHS_MAX_ENTRIES=${INFOPT_GRAPHS_MAX_ENTRIES:-1}
export INFOPT_GRAPHS_EMPTY_CACHE_GUARD=${INFOPT_GRAPHS_EMPTY_CACHE_GUARD:-1}
# Use the prebuilt fast LayerNorm that matches the installed torch version.
if [ -z "${INFOPT_FASTLN_PREBUILT:-}" ]; then
  # PyPI's metadata omits the local tag, such as +cu130, so read it from torch/version.py.
  _fpf_q="import importlib.metadata as m, os, re; v = m.version('torch'); p = m.distribution('torch').locate_file('torch/version.py'); t = p.read_text(errors='replace') if '+' not in v and p.is_file() and os.access(p, os.R_OK) else ''; f = re.search(r'^__version__\b[^=\n]*=\s*[\x27\x22]([^\x27\x22]+)[\x27\x22]', t, re.M); print(f.group(1) if f and f.group(1).split('+')[0] == v else v)"
  _fpf_tv=$( (python -I -c "$_fpf_q" 2>/dev/null || python3 -I -c "$_fpf_q" 2>/dev/null || true) | tail -1 | tr -d "[:space:]")
  for _fpf_pd in "$FPF_HOME"/third_party/fastln_prebuilt*/; do
    [ -f "$_fpf_pd/manifest.json" ] || continue
    _fpf_mt=$(python -I -c "import json,sys; print(json.load(open(sys.argv[1]))['torch'])" "$_fpf_pd/manifest.json" 2>/dev/null | tr -d "[:space:]")
    if [ -n "$_fpf_tv" ] && [ "$_fpf_mt" = "$_fpf_tv" ]; then export INFOPT_FASTLN_PREBUILT="${_fpf_pd%/}"; break; fi
  done
fi
# Select the kernels for the 64-channel template pair stack. Their FPF_OPS entries must come after those set above.
if [ "$_fpf_arm" = "T" ]; then _c64_tm=esm; else _c64_tm=tmk3; fi
case "${PTX_TEMPL_TRIMUL:-$_c64_tm}" in 0|off) unset PTX_TEMPL_TRIMUL ;; tmk3|esm) export PTX_TEMPL_TRIMUL="${PTX_TEMPL_TRIMUL:-$_c64_tm}" ;; *) echo "[FPF env.sh] Invalid PTX_TEMPL_TRIMUL=${PTX_TEMPL_TRIMUL}, expected tmk3, esm or 0. Falling back to $_c64_tm." >&2; export PTX_TEMPL_TRIMUL=$_c64_tm ;; esac; unset _c64_tm
# PTX_TEMPL_TRIATT applies only in mode T.
if [ "$_fpf_arm" = "T" ]; then case "${PTX_TEMPL_TRIATT:-core}" in 0|off) unset PTX_TEMPL_TRIATT ;; core|native|sm90a|k2b) export PTX_TEMPL_TRIATT="${PTX_TEMPL_TRIATT:-core}" ;; *) echo "[FPF env.sh] Invalid PTX_TEMPL_TRIATT=${PTX_TEMPL_TRIATT}, expected core, native, sm90a, k2b or 0. Falling back to core." >&2; export PTX_TEMPL_TRIATT=core ;; esac; else unset PTX_TEMPL_TRIATT; fi
if [ -n "${PTX_TEMPL_TRIMUL:-}${PTX_TEMPL_TRIATT:-}" ]; then export FPF_OPS="${FPF_OPS:+$FPF_OPS,}trimul_out=ptx_c64_routes:trimul_out,trimul_in=ptx_c64_routes:trimul_in"; fi
# A later entry for the same op overrides an earlier one.
if [ -n "${FPF_OPS_EXTRA:-}" ]; then export FPF_OPS="${FPF_OPS:+$FPF_OPS,}${FPF_OPS_EXTRA}"; fi
_fpf_tm=cueq+L1; case "${FPF_OPS:-}" in *ptx_trimul_routes*) _fpf_tm="core:${PTX_TRIMUL:-?}";; *fpf_smalln*) _fpf_tm="core:${PTX_TRIMUL:-?}(smalln_att_gate<${PTX_T_MIN_TOKENS:-0})";; esac
# Reduce memory use on long inputs unless PTX_FPF_XL=0.
if [ "${PTX_FPF_XL:-1}" != "0" ]; then
  export PTX_FPF_XL=1 PTX_FPF_CHUNK_TOK=${PTX_FPF_CHUNK_TOK:-auto} PTX_XL_PAD8_MAX_TOK=${PTX_XL_PAD8_MAX_TOK:-auto} PTX_BLK_GRAPH_MEM_GB=${PTX_BLK_GRAPH_MEM_GB:-auto}
  export PTX_FPF_CHUNK_MODE=${PTX_FPF_CHUNK_MODE:-prologue} PTX_BLOCKFUSE_XL=${PTX_BLOCKFUSE_XL:-1}
  if [ -z "${PYTORCH_CUDA_ALLOC_CONF:-}" ] && [ "${PTX_FPF_XL_ALLOC:-1}" != "0" ]; then export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; fi
else unset PTX_FPF_XL; fi
echo "KIT_SPEC kit=FLASHPAIRFORMER_v0.6.3 arm=$_fpf_arm levers: BLK2 T1=$PTX_T1_TRANS transition=$PTX_TRANSITION NM=$PTX_NOMASK PWAZ=$PTX_PWA_ZCACHE att=${PTX_BLK_ATT:-cueq} keep_pool=${PTX_KEEP_POOL:-0} summary_host=${PTX_SUMMARY_HOST:-0} trimul=$_fpf_tm graph=${PTX_BLK_GRAPH:-0} graph_max=${PTX_BLK_GRAPH_MAX:-8} graph_mem=${PTX_BLK_GRAPH_MEM_GB:-unset} xl=$( [ -n "${PTX_FPF_XL:-}" ] && echo "on(chunk=$PTX_FPF_CHUNK_TOK,mode=${PTX_FPF_CHUNK_MODE:-stock},blockfuse=${PTX_BLOCKFUSE_XL:-0},pad8max=$PTX_XL_PAD8_MAX_TOK,alloc=${PYTORCH_CUDA_ALLOC_CONF:-default})" || echo off ) sampler_cache=${INFOPT_GRAPHS_MAX_ENTRIES:-8}(guard=${INFOPT_GRAPHS_EMPTY_CACHE_GUARD:-1}) sampler=$( [ -n "${PTX_SAMPLER_GRAPH:-}" ] && echo "graph${PTX_SAMPLER_HOIST:++hoist}<=${PTX_SAMPLER_GRAPH_MAXTOK:-all}tok(refused-under-PTX_DET)" || echo stock ) mkpf=${PTX_MK_PF:-off} trimul_exact_nmax=${FPF_TRIMUL_EXACT_NMAX:-1536} torch=${_fpf_tv:-n/a} fastln_prebuilt=${INFOPT_FASTLN_PREBUILT:-unset} glue2=${PTX_GLUE_V2:-0} pad8=${PTX_E_PAD8:-0} chunked=${PTX_BLK_CHUNKED:-0} tmpl_strided=${PTX_V02_TMPL:-0} t_min_tokens=${PTX_T_MIN_TOKENS:-0} deadskip=${PTX_DEADSKIP:+on}${PTX_DEADSKIP:-off} graph_max=${PTX_BLK_GRAPH_MAX:-8} graph_mem_gb=${PTX_BLK_GRAPH_MEM_GB:-auto25%} sampler_graph=${PTX_SAMPLER_GRAPH:-0} sampler_hoist=${PTX_SAMPLER_HOIST:-0} | all levers: blk=${PTX_BLK:-} chunked=${PTX_BLK_CHUNKED:-} padded=${PTX_BLK_PADDED:-0} pad8=${PTX_E_PAD8:-0}(min=${PTX_E_PAD8_MIN_TOKENS:-}) glue_v2=${PTX_GLUE_V2:-0} deadskip=$( [ -n "${PTX_DEADSKIP:-}" ] && echo on || echo off ) msablk=${PTX_V02_MSABLK:-0} tmpl=${PTX_V02_TMPL:-0} tmpl_dedupe=${PTX_TEMPL_DEDUPE:-0} fpf_ops=${FPF_OPS:-} smalln=${FPF_SMALLN:-0} t_trimul=${PTX_T_TRIMUL:-} tmin=${PTX_T_MIN_TOKENS:-} tmax=${PTX_T_MAX_TOKENS:-} trimul_exact_nmax=${FPF_TRIMUL_EXACT_NMAX:-} lazy_init=${PTX_LAZY_INIT:-0} sampler_hoist=${PTX_SAMPLER_HOIST:-0} sampler_maxtok=${PTX_SAMPLER_GRAPH_MAXTOK:-} graphs_cache=${INFOPT_GRAPHS_MAX_ENTRIES:-} ec_guard=${INFOPT_GRAPHS_EMPTY_CACHE_GUARD:-} sm100f_guard=${PTX_SM100F_GUARD:-} det=${PTX_DET:-0} ln=${LAYERNORM_TYPE:-} prebuilt=$( [ -n \"${INFOPT_FASTLN_PREBUILT:-}\" ] && basename \"$INFOPT_FASTLN_PREBUILT\" || echo none ) alloc=${PYTORCH_CUDA_ALLOC_CONF:-default}"
unset _fpf_add _fpf_arm _fpf_tm _fpf_cc _fpf_tv _fpf_pd _fpf_mt _fpf_q
