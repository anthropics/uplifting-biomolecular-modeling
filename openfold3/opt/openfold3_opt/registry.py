"""Metadata for each of this kit's optimizations."""

from dataclasses import dataclass
from typing import Dict, Tuple

FORWARD = "forward"
OUTPUT = "output"  # Optimizations that run in the output writer, after the model forward.
EXACT, TOLERANCE = "exact", "tolerance"
T_LINEAR = "openfold3.core.model.primitives.linear"
T_DIFFUSION = "openfold3.core.model.structure.diffusion_module"
T_MODEL = "openfold3.projects.of3_all_atom.model"
T_WRITER = "openfold3.core.runners.writer"
T_HEADS = "openfold3.core.model.heads.prediction_heads"
T_CKPT = "openfold3.core.utils.checkpoint_loading_utils"
T_MSA_IO = "openfold3.core.data.io.sequence.msa"


@dataclass(frozen=True)
class Lever:
    name: str
    kit: str  # Key in modes.KITS or modes.PACKAGE_HOOKS.
    cls: str  # forward | output
    tier: str  # exact | tolerance
    env_keys: Tuple[str, ...]  # Environment variables the kit reads. Values are in modes.LINES.
    description: str
    marker: str
    source: str  # Files that implement or document it.
    modes: Tuple[str, ...] = ()  # Informational list of modes that enable it, such as `fast` or `big/resident`.
    target: str = ""  # Upstream module that must be imported before the optimization counts as applied.


LEVERS: Dict[str, Lever] = {
    l.name: l
    for l in [
        Lever(
            "fast_init",
            "fast_inference",
            FORWARD,
            EXACT,
            ("OF3_FAST_INIT",),
            "skips the CPU-side random weight initialization that loading the checkpoint overwrites",
            "[of3_levers] fast-init enabled",
            "of3_levers/sitecustomize.py",
            ("exact", "fast", "big/resident"),
            T_LINEAR,
        ),
        Lever(
            "cuda_graphs",
            "fast_inference",
            FORWARD,
            EXACT,
            ("OF3_CUDA_GRAPHS",),
            "captures one denoising step per input shape as a CUDA graph and replays it for later steps and inputs",
            "[of3_graphs]",
            "of3_levers/sitecustomize.py; of3_levers/of3_graphs.py",
            ("exact", "fast"),
            T_DIFFUSION,
        ),
        Lever(
            "graphs_strict", "fast_inference", FORWARD, EXACT, ("OF3_GRAPHS_STRICT",),
            "raises an error if CUDA graph capture fails instead of falling back to eager execution",
            "", "of3_levers/of3_graphs.py:381", ("exact", "fast"), T_DIFFUSION,
        ),
        Lever(
            "templ_distinct",
            "trunk_kernels",
            FORWARD,
            EXACT,
            ("OF3T_TEMPL_DISTINCT",),
            "with --use-templates false, runs the identical dummy templates through the template pair stack only once",
            "[of3t_levers] installed:",
            "of3t_hook/sitecustomize.py:34,94-95",
            ("exact", "fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "paircache",
            "trunk_kernels",
            FORWARD,
            EXACT,
            ("OF3T_PAIRCACHE",),
            "computes the conditioned pair representation and the pair biases of the diffusion transformer once per "
            "sampling run instead of at every step",
            "[of3t_paircache] installed",
            "of3t_hook/sitecustomize.py:35,96; of3t_hook/of3t_paircache.py",
            ("exact", "fast"),
            T_MODEL,
        ),
        Lever(
            "trimul_cueq",
            "trunk_kernels",
            FORWARD,
            TOLERANCE,
            ("OF3T_TRIMUL",),
            "triangle multiplicative update through the cuEquivariance fused kernel, in the fp32/TF32 precision that "
            "OpenFold3 uses (results differ in rounding)",
            # Not enabled by any mode.
            "[of3t_levers] installed:",
            "of3t_hook/of3t_levers.py",
            (),
            T_MODEL,
        ),
        Lever(
            "trimul_v4",
            "cells",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_PAIR",),
            "runs the pair stack's triangle multiplicative updates on a fused kernel (fpf_trimul_v4) for c_z = "
            "c_hidden in {128,256}, falling back to the mode's TriMul for unsupported token counts "
            "(trimul_provider handles the template stack, c = 64)",
            "[openfold3-opt/pairfused] installed",
            "opt/openfold3_opt/cells/pairfused.py; opt/openfold3_opt/hooks/cells/sitecustomize.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "trimul_provider",
            "cells",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_TRIMUL_PROVIDER",),
            "selects the triangle multiplication kernel for each kind of call from the tuned configurations in "
            "TRIMUL_CELLS.json (OPENFOLD3_OPT_TRIMUL_WORD overrides the choice)",
            "[openfold3-opt/pairfused] trimul_provider:",
            "opt/openfold3_opt/cells/pairfused.py; opt/openfold3_opt/of3_trimul.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "triatt_block",
            "cells",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_PAIR", "OPENFOLD3_OPT_PAIR_IMPL"),
            "runs the pair stack's starting and ending triangle attention as a fused block where supported",
            "[openfold3-opt/pairfused] installed",
            "opt/openfold3_opt/cells/pairfused.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "triatt_provider",
            "cells",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_PAIR_CORE",),
            "selects the triangle attention kernel for each kind of call from the tuned configurations in "
            "TRIATTN_CELLS.json, and uses the listed fallback kernel if the selected one cannot run (for example, "
            "when there is no prebuilt binary for the installed PyTorch ABI)",
            "[openfold3-opt/pairfused] installed",
            "opt/openfold3_opt/cells/pairfused.py; opt/openfold3_opt/of3_triattn.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "pair_transition",
            "cells",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_PAIR",),
            "runs the trunk's SwiGLU transitions as one fused kernel, without storing the hidden "
            "activations in GPU memory",
            "[openfold3-opt/pairfused] installed",
            "opt/openfold3_opt/cells/pairfused.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "rollout_bf16",
            "cells",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_ROLLOUT",),
            "runs the diffusion denoiser under 16-bit autocast instead of fp32, keeping the atom coordinate "
            "modules and the sampler's update arithmetic in fp32",
            "[openfold3-opt/rollout] installed",
            "opt/openfold3_opt/cells/rollout.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "dit_attn",
            "cells",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_DIT", "OPENFOLD3_OPT_DIT_MIN_TOKENS", "OPENFOLD3_OPT_DIT_CORE"),
            "runs the diffusion transformer's attention with pair bias on a flash kernel for sufficiently large inputs",
            "[openfold3-opt/dit_attn] installed",
            "opt/openfold3_opt/cells/dit_attn.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "dit_glue",
            "cells",
            FORWARD,
            TOLERANCE,
            (
                "OPENFOLD3_OPT_DIT_GLUE",
                "OPENFOLD3_OPT_DIT_GLUE_MIN_TOKENS",
                "OPENFOLD3_OPT_DIT_GLUE_CORE",
                "OPENFOLD3_OPT_DIT_GLUE_ROWS",
            ),
            "runs each diffusion transformer block as a short sequence of fused kernels where supported",
            "[openfold3-opt/dit_glue] installed",
            "opt/openfold3_opt/cells/dit_glue.py",
            ("fast",),
            T_MODEL,
        ),
        Lever(
            "apb_trunk",
            "cells",
            FORWARD,
            TOLERANCE,
            (
                "OPENFOLD3_OPT_APB_TRUNK",
                "OPENFOLD3_OPT_APB_TRUNK_MIN_TOKENS",
                "OPENFOLD3_OPT_APB_TRUNK_HIGH_PRECISION",
                "OPENFOLD3_OPT_APB_TRUNK_SCOPE",
                "OPENFOLD3_OPT_APB_TRUNK_PRODUCER",
            ),
            "runs the pairformer's attention with pair bias as one fused kernel, falling back to the original "
            "forward where not supported",
            "[openfold3-opt/apb_trunk] installed",
            "opt/openfold3_opt/cells/apb_trunk.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "templ_embed",
            "cells",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_TEMPL_EMBED",),
            "computes the template embedder's input features and the template average with "
            "fused kernels where supported",
            "[openfold3-opt/templ_embed] installed",
            "opt/openfold3_opt/cells/templ_embed.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "token_agg",
            "cells",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_TOKEN_AGG",),
            "averages atom features into tokens with one deterministic segment-reduce kernel instead of a scatter-add",
            "[openfold3-opt/token_agg] installed",
            "opt/openfold3_opt/cells/token_agg.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "atom_window",
            "cells",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_ATOM_WINDOW", "OPENFOLD3_OPT_ATOM_WINDOW_PRECISION", "OPENFOLD3_OPT_ATOM_WINDOW_INV"),
            "runs the diffusion sampler's local atom attention on two fused kernels, falling back to the original "
            "block where not supported",
            "[openfold3-opt/atom_window] installed",
            "opt/openfold3_opt/cells/atom_window.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "atom_hoist",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_ATOM_HOIST", "OPENFOLD3_OPT_ATOM_HOIST_MAX_GB", "OPENFOLD3_OPT_ATOM_HOIST_INV"),
            "computes the atom path's step-invariant work once per sampling run instead of at every denoiser "
            "step, with identical output",
            "[openfold3-opt/atom_hoist] installed",
            "opt/openfold3_opt/cells/atom_hoist.py",
            ("exact", "fast"),
            T_MODEL,
        ),
        Lever(
            "castcache",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_CASTCACHE",),
            "caches the bf16 copies of the Linear and LayerNorm weights instead of casting them on every "
            "call, with identical output",
            "[openfold3-opt/castcache] installed",
            "opt/openfold3_opt/cells/castcache.py",
            ("exact", "fast"),
            T_MODEL,
        ),
        Lever(
            "exactln",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_EXACTLN", "OPENFOLD3_OPT_EXACTLN_WORD"),
            "runs LayerNorm on a replica of PyTorch's kernel where it gives identical output and is at "
            "least as fast as F.layer_norm",
            "[openfold3-opt/exactln] installed",
            "opt/openfold3_opt/cells/exactln.py; opt/openfold3_opt/of3_exactln.py; "
            "opt/openfold3_opt/hooks/cells/sitecustomize.py",
            ("exact",),
            T_MODEL,
        ),
        Lever(
            "ln_provider",
            "cells",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_LN_PROVIDER", "OPENFOLD3_OPT_LN_TIER", "OPENFOLD3_OPT_LN_WORD"),
            "selects the fastest LayerNorm kernel in fast mode and the lowest-memory one in big mode "
            "(results may differ slightly)",
            "[openfold3-opt/ln_provider] installed",
            "opt/openfold3_opt/cells/ln_provider.py; opt/openfold3_opt/of3_exactln.py; "
            "opt/openfold3_opt/hooks/cells/sitecustomize.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "triatt_exact",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_TRIATT_EXACT",),
            "runs the exact mode's cuEquivariance triangle attention through the dispatcher, which calls the library "
            "or a kernel that matches it, with identical output",
            "[openfold3-opt/triattn] triatt_exact: installed",
            "opt/openfold3_opt/cells/triatt_exact.py; opt/openfold3_opt/of3_triattn.py",
            ("exact",),
            T_MODEL,
        ),
        Lever(
            "trimul_exact",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_TRIMUL_EXACT",),
            "the pair stacks' triangle multiplicative updates (outgoing + incoming) served by the core's ONE "
            "triangle-multiplication provider (opt_core.kernels.trimul, cell table TRIMUL_CELLS.json, binding "
            "opt_core.trimul.by_word) on word exact: per call class the exact-class row the table measured bitwise "
            "and at or above the line's op; the line's own call everywhere else, by name; a kernel row serves a "
            "class only after its first eager call proved torch.equal against the line's statement (a class whose "
            "bits differ is refused for the process, named)",
            "[openfold3-opt/trimul_exact] installed",
            "opt/openfold3_opt/cells/trimul_exact.py",
            ("exact",),
            T_MODEL,
        ),
        Lever(
            "trimul_form",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_TRIMUL_EXACT_FORM",),
            "extends trimul_exact to triangle multiplication calls that use the module's own code path "
            "instead of cuEquivariance",
            # Not enabled by any mode.
            "[openfold3-opt/trimul_form] armed",
            "opt/openfold3_opt/cells/trimul_form.py; opt/openfold3_opt/cells/trimul_exact.py",
            (),
            T_MODEL,
        ),
        Lever(
            "transition_exact",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_TRANSITION_EXACT",),
            "runs SwiGLU transitions in exact mode on a Triton kernel where it gives identical output",
            "[openfold3-opt/transition_exact] installed",
            "opt/openfold3_opt/cells/transition_exact.py; opt/openfold3_opt/of3_transition.py",
            ("exact",),
            T_MODEL,
        ),
        Lever(
            "apb_hoist",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_APB_HOIST",),
            "computes the attention key-mask bias once per pairformer stack call instead of in every "
            "block, with identical output",
            "[openfold3-opt/apb_hoist] installed",
            "opt/openfold3_opt/cells/apb_hoist.py",
            ("exact", "fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "trunk_graph",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_TRUNK_GRAPH", "OPENFOLD3_OPT_TRUNK_GRAPH_NMAX"),
            "captures the pairformer stack as a CUDA graph and replays it, for inputs of up to "
            "OPENFOLD3_OPT_TRUNK_GRAPH_NMAX tokens",
            "[openfold3-opt/trunk_graph] installed",
            "opt/openfold3_opt/cells/trunk_graph.py",
            ("fast",),
            T_MODEL,
        ),
        Lever(
            "post_release",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_POST_RELEASE", "OPENFOLD3_OPT_POST_RELEASE_NTOK", "OPENFOLD3_OPT_POST_RELEASE_MIN_FREE_GB"),
            "frees cached GPU memory and CUDA graphs after sampling when the input is large or free memory is low",
            "[openfold3-opt/post_release] installed",
            "opt/openfold3_opt/cells/post_release.py",
            ("exact", "fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "tuner_guard",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_TUNER_GUARD",),
            "makes the chunk-size tuner retune instead of raising an error when the argument "
            "structure changes between calls",
            "[openfold3-opt/tuner_guard] installed",
            "opt/openfold3_opt/cells/tuner_guard.py",
            ("fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "sync_hoist",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_SYNC_HOIST",),
            "copies the recycle loop's GPU values to the host once per trunk call instead of on every pass",
            "[openfold3-opt/sync_hoist] installed",
            "opt/openfold3_opt/cells/sync_hoist.py",
            ("exact", "fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "fastjson",
            "cells",
            OUTPUT,
            EXACT,
            ("OPENFOLD3_OPT_FASTJSON", "OPENFOLD3_OPT_FASTJSON_ROUTE"),
            "writes the confidence JSON files with a faster encoder that produces identical output",
            "[openfold3-opt/fastjson] installed",
            "opt/openfold3_opt/cells/fastjson.py",
            ("exact", "fast", "big/resident", "big/tp"),
            T_WRITER,
        ),
        Lever(
            "writer_overlap",
            "cells",
            OUTPUT,
            EXACT,
            ("OPENFOLD3_OPT_WRITER_OVERLAP", "OPENFOLD3_OPT_WRITER_OVERLAP_ROUTE"),
            "writes each input's output files in a background worker while the next input is processed "
            "(OPENFOLD3_OPT_WRITER_OVERLAP_ROUTE=process|thread|sync), with identical output",
            "[openfold3-opt/writer_overlap] installed",
            "opt/openfold3_opt/cells/writer_overlap.py",
            ("exact", "fast", "big/resident"),
            T_WRITER,
        ),
        Lever(
            "hostfeat",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_HOSTFEAT", "OPENFOLD3_OPT_HOSTFEAT_PARTS"),
            "parses a3m MSAs and maps MSA letters to indices with numpy instead of Python "
            "loops, with identical features",
            "[openfold3-opt/hostfeat] installed",
            "opt/openfold3_opt/cells/hostfeat.py",
            ("exact", "fast", "big/resident", "big/tp"),
            T_MSA_IO,
        ),
        Lever(
            "ckpt_mmap",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_CKPT_MMAP",),
            "loads the checkpoint with torch.load(mmap=True) so its tensors are memory-mapped "
            "instead of copied into host memory",
            "[openfold3-opt/ckpt_mmap] installed",
            "opt/openfold3_opt/cells/ckpt_mmap.py",
            ("exact", "fast", "big/resident", "big/tp"),
            T_CKPT,
        ),
        Lever(
            "postfwd_mem",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_POSTFWD_MEM", "OPENFOLD3_OPT_POSTFWD_MEM_MIB"),
            "computes confidence scores in row blocks under a memory budget (OPENFOLD3_OPT_POSTFWD_MEM_MIB)",
            "[openfold3-opt/postfwd_mem] installed",
            "opt/openfold3_opt/cells/postfwd_mem.py; opt/openfold3_opt/of3_postfwd.py",
            ("exact", "fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "loader_workers",
            "cells",
            FORWARD,
            EXACT,
            ("OPENFOLD3_OPT_LOADER_WORKERS", "OPENFOLD3_OPT_LOADER_WORKERS_CAP"),
            "limits the number of data loader workers to the number of inputs, with identical output",
            "[openfold3-opt/loader_workers] installed",
            "opt/openfold3_opt/cells/loader_workers.py; opt/openfold3_opt/of3_loader.py",
            ("exact", "fast", "big/resident"),
            T_MODEL,
        ),
        Lever(
            "tp_shard_s",
            "tp_rowpair",
            FORWARD,
            TOLERANCE,
            (),
            "shards the pair representation by rows across GPUs (results are not bitwise identical to single-GPU runs)",
            "[tp_rowpair hook r",
            "opt/openfold3_opt/tp_rowpair/__init__.py; opt/openfold3_opt/tp_rowpair/hook/sitecustomize.py; "
            "opt/openfold3_opt/tp_rowpair/env.py; opt/openfold3_opt/tp.py",
            ("big/tp",),
            T_MODEL,
        ),
        # Enabled by `big/tp`. ROWPAIR_TRIATT_CORE=torch disables the kernel.
        Lever(
            "tp_triatt",
            "tp_rowpair",
            FORWARD,
            TOLERANCE,
            (),
            "runs row-sharded triangle attention on a flash kernel (results not bitwise identical), printing one "
            "[tp_rowpair] TRIATT line per rank",
            "[tp_rowpair] TRIATT kernel=",
            "opt/openfold3_opt/tp_rowpair/pairstack.py (triatt_kernel, triatt_fns over "
            "opt_core.mem.rowpair.triatt.attention_core); opt/openfold3_opt/tp.py (census)",
            ("big/tp",),
            T_MODEL,
        ),
        # Enabled by `big/tp`. ROWPAIR_TRIMUL_KERNELS=torch disables the kernels.
        Lever(
            "tp_trimul",
            "tp_rowpair",
            FORWARD,
            TOLERANCE,
            (),
            "runs the row-sharded pair stack's triangle multiplication on fused kernels for c_z = c_hidden in "
            "{128,256} and inputs of at least 2048 tokens, falling back to OpenFold3's torch code otherwise, and "
            "prints one [tp_rowpair] TRIMUL line per rank (results are not bitwise identical to the torch code)",
            "[tp_rowpair] TRIMUL kernels=",
            "opt/openfold3_opt/tp_rowpair/pairstack.py (trimul_kernels, trimul_fns over "
            "opt_core.mem.rowpair.trimul_fused); opt/openfold3_opt/cells/pairfused.py (trimul_weights); "
            "opt/openfold3_opt/tp.py (census)",
            ("big/tp",),
            T_MODEL,
        ),
        Lever(
            "sample_loop",
            "tp_rowpair",
            FORWARD,
            TOLERANCE,
            (),
            "runs diffusion sampling and the confidence head in chunks so GPU memory does not depend "
            "on --num-diffusion-samples",
            "[sample_loop] samples=",
            "opt/openfold3_opt/sample_loop.py; opt/openfold3_opt/tp_rowpair/model.py (rollout_rows)",
            ("big/tp",),
            T_MODEL,
        ),
        Lever(
            "trimul_hostsnap",
            "offload",
            FORWARD,
            EXACT,
            ("OF3O_TRIMUL", "OF3O_ROWS"),
            "runs triangle multiplication in row blocks (OF3O_ROWS) from a pinned host copy of the pair tensor "
            "instead of a second GPU copy",
            "[of3o]",
            "offload/of3o/of3_offload.py:221-330",
            ("big/resident",),
            T_MODEL,
        ),
        Lever(
            "triatt_lean", "offload", FORWARD, EXACT, ("OF3O_TRIATT",),
            "runs the ending triangle attention on a transposed copy that is freed before the transition",
            "[of3o]", "offload/of3o/of3_offload.py:332-386", ("big/resident",), T_MODEL,
        ),
        Lever(
            "trans_inplace", "offload", FORWARD, EXACT, ("OF3O_TRANS",),
            "applies the pair transition in place in row blocks, without a full-size intermediate",
            "[of3o]", "offload/of3o/of3_offload.py:387-442", ("big/resident",), T_MODEL,
        ),
        Lever(
            "cond_once",
            "offload",
            FORWARD,
            EXACT,
            ("OF3O_COND", "OF3O_COND_ROWS"),
            "computes the diffusion conditioning's pair path once per input in row blocks (OF3O_COND_ROWS) and "
            "reuses it for every sample and step",
            "[of3o]",
            "offload/of3o/of3_offload.py:539-615",
            ("big/resident",),
            T_MODEL,
        ),
        Lever(
            "input_rows",
            "offload",
            FORWARD,
            EXACT,
            ("OF3O_INPUT", "OF3O_INPUT_ROWS", "OF3O_EMBED_ROWS"),
            "builds the input embedder's relative-position pair features (OF3O_INPUT_ROWS) and the pairformer "
            "embedding (OF3O_EMBED_ROWS) in row blocks, without an N×N×features intermediate",
            "[of3o]",
            "offload/of3o/of3_offload.py:444-537,1046-1131",
            ("big/resident",),
            T_MODEL,
        ),
        Lever(
            "recycle_rows",
            "offload",
            FORWARD,
            EXACT,
            ("OF3O_RUN_TRUNK", "OF3O_RECYCLE_ROWS"),
            "adds the recycling embedder's pair update in row blocks from the host copy (OF3O_RECYCLE_ROWS)",
            "[of3o]",
            "offload/of3o/of3_offload.py:680-814",
            ("big/resident",),
            T_MODEL,
        ),
        Lever(
            "templ_host",
            "offload",
            FORWARD,
            EXACT,
            ("OF3O_TEMPL", "OF3O_TEMPL_HOST", "OF3O_TEMPL_ROWS", "OF3O_TEMPL_EMBED_ROWS", "OF3O_TEMPL_DEDUP"),
            "keeps template pair features in host memory, embeds them in row blocks (OF3O_TEMPL_ROWS, "
            "OF3O_TEMPL_EMBED_ROWS) and removes duplicate templates",
            "[of3o]",
            "offload/of3o/of3_offload.py:1214-1408",
            ("big/resident",),
            T_MODEL,
        ),
        Lever(
            "conf_chunked",
            "offload",
            FORWARD,
            EXACT,
            ("OF3O_CONF_MODE", "OF3O_CONF_ROWS", "OF3O_CONF_MIN", "OF3O_CONF_TM_BACKEND"),
            "computes PAE, PDE, pLDDT and TM scores in row blocks",
            "[of3o]",
            "offload/of3o/of3_offload.py:1183-1244; offload/of3o/of3o_confidence.py; offload/of3o/of3o_blockreduce.py",
            ("big/resident",),
            T_MODEL,
        ),
        Lever(
            "confhead",
            "confhead",
            FORWARD,
            TOLERANCE,
            ("OPENFOLD3_OPT_CONFHEAD",),
            "evaluates the PAE and PDE confidence heads in row blocks without storing the full "
            "logits (requires conf_chunked)",
            "[openfold3-opt/confhead] installed",
            "opt/openfold3_opt/confhead.py; opt/openfold3_opt/hooks/confhead/sitecustomize.py",
            ("big/resident",),
            T_HEADS,
        ),
        Lever(
            "bigln_guard", "offload", FORWARD, EXACT, ("OF3O_LNSAFE",),
            "runs the model's LayerNorm on very large tensors in row blocks to stay within the 32-bit index limit",
            "[of3o]", "offload/of3o/of3_offload.py:1450-1508", ("big/resident",), T_MODEL,
        ),
        Lever(
            "host_pool",
            "offload",
            FORWARD,
            EXACT,
            ("OF3O_PIN_BUDGET_GB", "OF3O_PIN_POLICY"),
            "pool of host buffers for the row-block optimizations, with pinned memory limited to OF3O_PIN_BUDGET_GB",
            "[of3o]",
            "offload/of3o/of3_offload.py:103-158",
            ("big/resident",),
            T_MODEL,
        ),
        Lever(
            "chunk_pin",
            "offload",
            FORWARD,
            EXACT,
            ("OF3O_CHUNK",),
            "a fixed chunk plan from the environment for stacks whose tuners are disabled (big mode sets it in "
            "offload/config/stock_predict_c16.yml instead)",
            "[of3o]",
            "offload/of3o/of3_offload.py:90-99,160-219",
            (),
            T_MODEL,
        ),
        Lever(
            "alloc_expandable",
            "offload",
            FORWARD,
            EXACT,
            ("PYTORCH_CUDA_ALLOC_CONF",),
            "the expandable-segments CUDA allocator for the kit process, to reduce fragmentation at large N",
            "",
            "offload/of3o/of3_offload.py:1555-1612",
            ("fast", "big/resident"),
            T_MODEL,
        ),
    ]
}

# Environment variables that kit hooks read but that do not enable optimizations.
AIDS: Dict[str, str] = {
    "OF3_DETERMINISTIC": (
        "deterministic configuration: PyTorch deterministic algorithms with CUBLAS_WORKSPACE_CONFIG=:4096:8"
    ),
}


# Canonical strategy IDs from opt_core/STRATEGIES.json.
STRATEGY: Dict[str, str] = {
    "confhead": "F7.chunked_eval",
    "conf_chunked": "F7.chunked_eval",
}


def by_mode(mode_line: str) -> Tuple[str, ...]:
    """Return the optimizations whose `modes` field lists `mode_line`."""
    return tuple(n for n, l in LEVERS.items() if mode_line in l.modes)


# GPU architecture support, declared to opt_core.arch.
ARCH_PREFIX = "LOCAL.openfold3."  # Prefix of this kit's IDs in the arch registry.
TESTED_SM = ("sm90",)  # Architectures that every optimization is certified on (H100).
MIN_SM = "sm80"  # Minimum supported architecture, for bf16 and TF32 tensor cores.
# Optimizations also certified on sm80 (A100).
A100_TESTED = (
    "exactln", "ln_provider", "trimul_exact", "fast_init", "cuda_graphs", "graphs_strict", "templ_distinct",
    "paircache", "trimul_cueq", "trimul_v4", "triatt_block", "pair_transition", "rollout_bf16", "dit_attn", "dit_glue",
    "token_agg", "atom_window", "atom_hoist", "apb_trunk", "templ_embed", "castcache", "apb_hoist", "trunk_graph",
    "post_release", "tuner_guard", "alloc_expandable", "postfwd_mem", "loader_workers", "fastjson", "triatt_exact",
    "transition_exact", "triatt_provider", "tp_shard_s", "sample_loop", "ds4sci_line", "trimul_hostsnap", "triatt_lean",
    "trans_inplace", "cond_once", "input_rows", "recycle_rows", "templ_host", "bigln_guard", "host_pool", "sync_hoist",
)


def tested_sm(name: str) -> tuple:
    """Return the GPU architectures that optimization `name` was tested on, in ascending order."""
    return (("sm80",) if name in A100_TESTED else ()) + TESTED_SM


# Per-optimization support notes for opt_core.arch.
ARCH_NOTES = {
    "trimul_cueq": "cuequivariance_wheel_ships_per_arch_kernels",
    "trimul_v4": "triton_kernel_jit_compiled_per_sm;cells_keyed_cc|triton(opt_core kernels/fpf_trimul_v4/table.json)",
    "triatt_block": "triton_kernels_jit_compiled_per_sm;core_cell_table(opt_core.attn.pair_fused_cells.json)",
    "pair_transition": "triton_kernel_jit_compiled_per_sm;core_cell_table(opt_core.attn.pair_fused_cells.json)",
    "rollout_bf16": "torch_autocast_bf16;no_kernel_of_its_own",
    "dit_attn": "triton_kernel_jit_compiled_per_sm(apb_attn|dtk_kernels.flash_bias_attn)",
    "apb_trunk": "triton_kernel_jit_compiled_per_sm(apb_attn)",
    "dit_glue": "triton_kernels_jit_compiled_per_sm(dtk_kernels.ln_modulate|swiglu|gate_residual|flash_bias_attn)",
    "token_agg": "triton_kernel_jit_compiled_per_sm(dtk_kernels.seg_reduce)",
    "atom_window": "triton_kernels_jit_compiled_per_sm(atom_window.ln_qkvg|window_attn)",
    "templ_embed": "triton_kernels_jit_compiled_per_sm(templ_embed)",
    "atom_hoist": "engine_statements_memoised;no_kernel_of_its_own",
    "castcache": "engine_statements_memoised;no_kernel_of_its_own",
    "exactln": (
        "nvrtc_kernel_jit_compiled_per_sm(opt_core.kernels.ln exactln: cubin cached under MODEL_OPT_JIT_ROOT/exactln "
        "when writable, else compiled per process at install; variant triton "
        "jit_compiled_per_sm);core_cell_table(opt_core.kernels.ln LN_CELLS.json cc 9.0|8.0)"
    ),
    "ln_provider": (
        "nvrtc_kernel_jit_compiled_per_sm(opt_core.kernels.ln exactln) + "
        "triton_kernels_jit_compiled_per_sm(opt_core.kernels.ln fastln / ln_rows: cached under TRITON_CACHE_DIR, "
        "otherwise compiled per process)"
    ),
    "triatt_provider": (
        "core_cell_table(opt_core.kernels.triattn.TRIATTN_CELLS.json:cc9.0+8.0);triton_rows_jit_compiled_per_sm"
    ),
    "trimul_provider": "core_cell_table(opt_core.kernels.trimul.TRIMUL_CELLS.json:cc9.0+8.0);triton_rows_jit_compiled_per_sm(esm_v5_fwd:tl.make_tensor_descriptor>=triton3.6);kit_row_v4_per_cc_cells",
    "triatt_exact": "core_cell_table(opt_core.kernels.triattn.TRIATTN_CELLS.json);library_call_by_name(per_head_where_the_cell_says)",
    "trimul_exact": "core_cell_table(opt_core.kernels.trimul.TRIMUL_CELLS.json:cc9.0+8.0);exact_rows(bit_proven_per_class);line_by_name_elsewhere",
    "trimul_form": "core_exact_tier_form_of3_module->row_of3_form(opt_core.kernels.trimul.of3_form:cublas_gemms+aten_or_exactln_layernorm,no_arch_specific_kernel;form_cells_cc9.0);bit_proven_per_class_and_shape_in_process;module_by_name_on_a_differing_shape",
    "transition_exact": "core_transition_provider(opt_core.kernels.transition:tier_word_exact,form_liger;cells+floors=TRANSITION_CELLS.json:cc9.0+8.0,per_stack_vouch);triton_kernel_jit_compiled_per_sm;stock_winner_or_unvouched_cell_runs_the_module_by_name;bitwise_checked_sm90_sm80",
    "apb_hoist": "engine_statements_memoised;no_kernel_of_its_own",
    "trunk_graph": "cuda_graph_capture_of_the_engine_stack;no_kernel_of_its_own",
    "post_release": "allocator_and_graph_state_release;no_kernel_of_its_own",
    "tuner_guard": "engine_tuner_comparison_guarded;no_kernel_of_its_own",
    "sync_hoist": "recycle_loop_readbacks_served_once_per_trunk_call;no_kernel_of_its_own",
    "fastjson": "host_side_json_text_rendering;no_kernel_of_its_own;no_gpu_code",
    "writer_overlap": "host_side_output_writing_overlapped_with_the_next_item;no_kernel_of_its_own;no_gpu_code",
    "hostfeat": "host_side_featurisation_in_numpy;no_kernel_of_its_own;no_gpu_code",
    "ckpt_mmap": "host_side_checkpoint_read;no_kernel_of_its_own;no_gpu_code",
    "postfwd_mem": "engine_scoring_statements_blockwise;no_kernel_of_its_own",
    "loader_workers": "engine_dataloader_worker_count;no_kernel_of_its_own",
    "tp_shard_s": "collectives_plus_the_engine_statements;chunk_plan_is_the_80GB_card_table(tp.CHUNK_PLAN)",
    "sample_loop": "engine_statements_on_fewer_samples;no_kernel_of_its_own",
}


# The DS4Sci path needs DeepSpeed's evoformer attention op.
ARCH_LINES = {"ds4sci_line": "deepspeed_evoformer_attn_op_compiled_per_image"}


def declare_arch() -> dict:
    """Declare each optimization and the DS4Sci path in opt_core.arch.

    Idempotent. Returns {name: Support}.
    """
    from opt_core import arch

    out = {}
    for name in LEVERS:
        out[name] = arch.declare(
            ARCH_PREFIX + name, certified=tested_sm(name), min_sm=MIN_SM, note=ARCH_NOTES.get(name)
        )
    for name, note in ARCH_LINES.items():
        out[name] = arch.declare(ARCH_PREFIX + name, certified=tested_sm(name), min_sm=MIN_SM, note=note)
    return out


def card_table(sms=None) -> dict:
    """Return {optimization: {sm: support}} for this kit from the arch registry."""
    from opt_core import arch

    declare_arch()
    return {
        name[len(ARCH_PREFIX) :]: row
        for name, row in arch.card_table([ARCH_PREFIX + n for n in list(LEVERS) + list(ARCH_LINES)], sms).items()
    }
