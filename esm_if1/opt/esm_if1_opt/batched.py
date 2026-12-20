"""Batched sampling for ESM-IF1 inverse folding.

Upstream's `GVPTransformerModel.sample()` (`esm/inverse_folding/gvp_transformer.py:88-140`) takes
one backbone per call, with a batch size of 1 (lines `:104`, `:109-110`, `:132`, `:137`). The
example script calls it once per sequence (examples/inverse_folding/sample_sequences.py:32-34). The
batched steps follow lines 102-105, 108-110, 119, 126-131, 132-136 and 137-140 of
gvp_transformer.py, and the masked-position check at line 135 covers the whole batch. At B = 1 the
output matches `model.sample()` at the same generator state.

`--multichain-backbone` builds rows as in multichain_util.py:93-103, using `_concatenate_coords`.
`--nogpu` follows lines `:21`, `:45` of the example script, moving the model to the GPU follows
lines 21-22, loading the model follows sample_sequences.py:114-115, and the FASTA records follow
lines 37-38.

This driver runs the same statements over B rows per forward.
"""

import contextlib
import operator
import os
import sys
from pathlib import Path

DEFAULT_SEED = 37  # Must match det.DEFAULT_SEED.
DEFAULT_BATCH = 64
ENCODER_BYTES = 1_600_000  # Approximate encoder bytes per residue.
BATCH_AXIS = {"encoder_out": 1, "encoder_padding_mask": 0, "encoder_embedding": 0, "encoder_states": 1}
DEFAULT_CHAIN = None
DEFAULT_OUTPATH = "output/sampled_seqs.fasta"
UNSEEDED_ENV = "ESM_IF1_UNSEEDED"  # Set by the design command when it picked the seed at random.


def driver_arguments(p):
    """Add upstream sample_sequences.py's own arguments with its names and defaults, plus the driver's own."""
    p.add_argument("pdbfile", nargs="?", default=None, help="input filepath, either .pdb or .cif (or use --input)")
    p.add_argument(
        "--input", default=None, help="a .pdb or .cif file, or a directory of them (processed in order of file name)"
    )
    p.add_argument(
        "--out",
        default=None,
        help=(
            "output directory; sequences are saved to OUT/seqs/<input name>.fasta, and run details "
            "to OUT/opt_manifest.json"
        ),
    )
    p.add_argument(
        "--outpath",
        type=str,
        default=None,
        help=(
            "output filepath for saving sampled sequences, for a single input structure (default without "
            f"--out: {DEFAULT_OUTPATH})"
        ),
    )
    p.add_argument("--chain", type=str, help="chain id for the chain of interest", default=DEFAULT_CHAIN)
    p.add_argument("--temperature", type=float, help="temperature for sampling, higher for more diversity", default=1.0)
    p.add_argument("--num-samples", type=int, help="number of sequences to sample", default=1)
    p.set_defaults(multichain_backbone=False)
    p.add_argument(
        "--multichain-backbone",
        action="store_true",
        help="use the backbones of all chains in the input for conditioning (requires --chain)",
    )
    p.add_argument(
        "--singlechain-backbone",
        dest="multichain_backbone",
        action="store_false",
        help="use the backbone of only target chain in the input for conditioning",
    )
    p.add_argument("--nogpu", action="store_true", help="Do not use GPU even if available")
    p.add_argument(
        "--seed",
        type=int,
        default=int.from_bytes(os.urandom(4), "big"),
        metavar="N",
        help=f"random seed for --mode fast (default: a new seed for each run, or {DEFAULT_SEED} with --det 1)",
    )
    p.add_argument(
        "--batch_size",
        "--batch",
        dest="batch",
        type=int,
        default=DEFAULT_BATCH,
        metavar="B",
        help=f"batch size for --mode fast (default: {DEFAULT_BATCH})",
    )
    return p


def batches(keys, num_samples, batch):
    """Yield lists of up to `batch` (backbone, sample) pairs whose backbones have equal `keys`."""
    cur = []
    for i, key in enumerate(keys):
        for s in range(num_samples):
            if cur and (len(cur) == batch or keys[cur[0][0]] != key):
                yield cur
                cur = []
            cur.append((i, s))
    if cur:
        yield cur


def complex_pattern(total_length, designed_length):
    """Build `partial_seq` as upstream's `sample_sequence_in_complex` does (multichain_util.py:97-100)."""
    if not 0 <= int(designed_length) <= int(total_length):
        raise ValueError(
            "complex_pattern: the designed chain (%d) cannot be longer than the whole complex (%d)"
            % (designed_length, total_length)
        )
    return ['<mask>'] * int(designed_length) + ['<pad>'] * (int(total_length) - int(designed_length))


def make_repeatable(model):
    """Add up the encoder's messages in a fixed order. On a GPU, PyG's sums round differently in every run."""
    import torch

    class InOrder(torch.Tensor):  # The tensors that PyG derives from the messages get this class too.
        def scatter_add_(self, dim, index, src):
            whole_rows = index.stride()[1:] == (0,) and index.shape == src.shape == (len(src), self.shape[1])
            if dim == 0 and whole_rows:
                return self.index_put_((index[:, 0],), src, accumulate=True)
            return super().scatter_add_(dim, index, src)

    for module in model.modules():
        if type(module).__name__ == 'MeanAggregation':
            module.register_forward_pre_hook(lambda _, args: (args[0].as_subclass(InOrder), *args[1:]))
            module.register_forward_hook(lambda _, args, mean: mean.as_subclass(torch.Tensor))


def encode(model, coords, padding_mask, confidence):
    """Run `model.encoder` in chunks if it needs over 3/4 of free GPU memory (3 GiB on CPU)."""
    import torch

    def joined(parts, axis):
        if isinstance(parts[0], dict):
            return {name: joined([part[name] for part in parts], axis) for name in parts[0]}
        return [joined(items, axis) for items in zip(*parts)] if isinstance(parts[0], list) else torch.cat(parts, axis)

    room = (
        (torch.cuda.mem_get_info(coords.device)[0] + torch.cuda.memory_reserved(coords.device)) // 4
        if coords.is_cuda
        else 2**30
    )
    row_bytes = ENCODER_BYTES * coords.shape[1]
    rows = max(1, room // row_bytes)
    if rows < len(coords) and len(coords) * row_bytes > 3 * room:
        calls = (
            model.encoder(*part) for part in zip(coords.split(rows), padding_mask.split(rows), confidence.split(rows))
        )
        first = next(calls)
        if first.keys() == BATCH_AXIS.keys():
            parts = [first, *calls]
            return {name: joined([part[name] for part in parts], axis) for name, axis in BATCH_AXIS.items()}
    return model.encoder(coords, padding_mask, confidence)


def sample_batch(model, coords_list, temperature, device, partial_seq=None, steps=None):
    """Batch `GVPTransformerModel.sample` (gvp_transformer.py:100-140) over B backbones.

    All backbones must have the same length. Each row uses `partial_seq` as in upstream lines
    111-113. Decoding stops after `steps` positions if given. Returns one sequence per backbone, as
    in upstream lines 137-140.
    """
    import torch
    import torch.nn.functional as F
    from esm.inverse_folding.util import CoordBatchConverter

    B = len(coords_list)
    L = len(coords_list[0])
    if any(len(c) != L for c in coords_list):
        raise ValueError("sample_batch: all backbones in a batch must have the same length")
    n_steps = L if steps is None else int(steps)
    if not 0 <= n_steps <= L:
        raise ValueError("sample_batch: steps (%d) must be between 0 and the backbone length (%d)" % (n_steps, L))
    batch_converter = CoordBatchConverter(model.decoder.dictionary)  # As in upstream line 102.
    # As in upstream lines 103-105, with one tuple per row.
    batch_coords, confidence, _, _, padding_mask = batch_converter(
        [(c, None, None) for c in coords_list], device=device
    )
    mask_idx = model.decoder.dictionary.get_idx('<mask>')  # As in upstream line 108.
    sampled_tokens = torch.full((B, 1 + L), mask_idx, dtype=int)  # As in upstream line 109, with B rows.
    sampled_tokens[:, 0] = model.decoder.dictionary.get_idx('<cath>')  # As in upstream line 110.
    if partial_seq is not None:  # As in upstream lines 111-113.
        if len(partial_seq) != L:
            raise ValueError(
                "sample_batch: partial_seq (%d tokens) must be the same length as the backbone (%d)"
                % (len(partial_seq), L)
            )
        sampled_tokens[:, 1:] = torch.tensor(
            [model.decoder.dictionary.get_idx(c) for c in partial_seq], dtype=sampled_tokens.dtype
        )
    incremental_state = dict()  # As in upstream line 116.
    encoder_out = encode(model, batch_coords, padding_mask, confidence)  # As in upstream line 119.
    if device:  # As in upstream lines 122-123.
        sampled_tokens = sampled_tokens.to(device)
    for i in range(1, n_steps + 1):  # As in upstream lines 126-136.
        logits, _ = model.decoder(sampled_tokens[:, :i], encoder_out, incremental_state=incremental_state)
        logits = logits.transpose(1, 2)[:, -1]  # [B, vocab], as in upstream line 132 at B = 1.
        logits /= temperature  # As in upstream line 133.
        probs = F.softmax(logits, dim=-1)  # As in upstream line 134.
        # As in upstream line 135. All rows share `partial_seq`, so one check covers the batch.
        if bool((sampled_tokens[:, i] == mask_idx).all()):
            sampled_tokens[:, i] = torch.multinomial(probs, 1).squeeze(-1)  # As in upstream line 136.
    out = []
    for b in range(B):  # As in upstream lines 137-140, for each row.
        sampled_seq = sampled_tokens[b, 1:]
        out.append(''.join([model.decoder.dictionary.get_tok(a) for a in sampled_seq]))
    return out


def sample_complex_batch(model, complexes, chain, temperature, device):
    """Batch `multichain_util.sample_sequence_in_complex` (multichain_util.py:80-104).

    Chains are joined with `_concatenate_coords`, designed chain first. All complexes must share the
    joined length and the designed chain's length. Returns the designed chain's sequence for each
    complex, as in upstream line 103.
    """
    from esm.inverse_folding.multichain_util import _concatenate_coords

    rows = [_concatenate_coords(coords, chain) for coords in complexes]  # As in upstream line 94, for each row.
    designed = len(complexes[0][chain])  # As in upstream line 93.
    total = len(rows[0])
    if any(len(r) != total for r in rows) or any(len(coords[chain]) != designed for coords in complexes):
        raise ValueError(
            "sample_complex_batch: all complexes in a batch must have the same total length and designed chain length"
        )
    # As in upstream lines 97-103.
    return [
        s[:designed]
        for s in sample_batch(
            model, rows, temperature, device, partial_seq=complex_pattern(total, designed), steps=designed
        )
    ]


def write_fasta(path, seqs):
    """Write upstream's record format (sample_sequences.py:37-38)."""
    # Duplicate fd 1 so a redirected stdout is not overwritten.
    with open(os.dup(1) if path == '/dev/stdout' else path, 'w') as f:
        for i, sampled_seq in enumerate(seqs):
            f.write(f'>sampled_seq_{i+1}\n')
            f.write(sampled_seq + '\n')


def print_recovery(path, native, seqs):
    """Print the share of native residues that each sequence recovers, to stderr like the kit's other output."""
    sys.stderr.write(f'Saving sampled sequences to {path}.\n')
    for seq in seqs:
        sys.stderr.write(f'Sequence recovery: {sum(map(operator.eq, native, seq)) / len(native)}\n')


@contextlib.contextmanager
def reading(path):
    try:
        yield
    except Exception as error:
        hint = " This is usually caused by a modified residue, a ligand or a missing chain." * isinstance(
            error, KeyError
        )
        sys.stderr.write(
            "[esm_if1-opt] ERROR: could not read %s (%s: %s).%s Skipping this file.\n"
            % (path, type(error).__name__, error, hint)
        )


def run(route, files, stems, out_paths, chain, temperature, num_samples, batch, seed, nogpu=False, multichain=False):
    """Sample sequences, write one FASTA per backbone and return the exit status."""
    import torch
    import esm
    import esm.inverse_folding
    import esm.inverse_folding.multichain_util
    from . import lines as L

    clocks = L.Clocks(route)
    coords, lengths, keys = [], [], []
    clocks.prepass_begin()
    readable = []
    for f, stem, out_path in zip(files, stems, out_paths):
        with reading(f):
            if multichain:
                c, native_seqs = esm.inverse_folding.multichain_util.extract_coords_from_complex(
                    esm.inverse_folding.util.load_structure(f)
                )
                length = sum(len(v) for v in c.values()) + 10 * (len(c) - 1)
                keys.append((length, len(c[chain])))
            else:
                c, native_seq = esm.inverse_folding.util.load_coords(f, chain)
                length = len(native_seq)
                keys.append(length)
            coords.append(c)
            lengths.append(length)
            readable.append((f, stem, out_path, native_seqs[chain] if multichain else native_seq))
    clocks.prepass_done(len(files))
    if not readable:
        return 1
    skipped = len(readable) < len(files)
    files, stems, out_paths, natives = zip(*readable)
    clocks.load_begin()
    model, alphabet = esm.pretrained.esm_if1_gvp4_t16_142M_UR50()
    model = model.eval()
    use_cuda = torch.cuda.is_available() and not nogpu
    if use_cuda:
        model = model.cuda()
        if UNSEEDED_ENV not in os.environ:
            make_repeatable(model)
    elif not nogpu:
        sys.stderr.write("[esm_if1-opt] WARNING: no usable GPU found. Running on the CPU, which is much slower.\n")
    device = torch.device('cuda') if use_cuda else None
    torch.manual_seed(int(seed))  # Seed once, after loading the model and before the first batch.
    clocks.load_done("cuda" if use_cuda else "cpu")

    for p in {os.path.dirname(os.path.abspath(p)) for p in out_paths}:
        Path(p).mkdir(parents=True, exist_ok=True)
    S = int(num_samples)
    results = [[None] * S for _ in files]
    written = set()
    k = 0
    rows_per_forward = int(batch)
    smaller = {}  # Reduced batch sizes, for the lengths that ran out of memory.
    with torch.inference_mode():
        for rows in batches(keys, S, rows_per_forward):
            k += 1
            backbones = sorted({i for i, _ in rows})
            clocks.begin_unit("batch%04d" % k, lengths[rows[0][0]])
            clocks.model_begin()
            seqs, key = [], keys[rows[0][0]]
            while part := [coords[i] for i, _ in rows[len(seqs) :][: smaller.get(key)]]:
                try:
                    if multichain:
                        seqs += sample_complex_batch(model, part, chain, temperature, device)
                    else:
                        seqs += sample_batch(model, part, temperature, device)
                    continue
                except torch.cuda.OutOfMemoryError as error:
                    if len(part) == 1:
                        smaller[key] = 0
                        sys.stderr.write(
                            "[esm_if1-opt] ERROR: skipping %s and any later input of the same length (%s: %s)\n"
                            % (files[rows[len(seqs)][0]], type(error).__name__, error)
                        )
                    else:
                        smaller[key] = (len(part) + 1) // 2
                        clocks.batch_reduced(smaller[key])
                        sys.stderr.write(
                            "[esm_if1-opt] WARNING: out of GPU memory. Retrying with a batch size of %d, which is "
                            "slower and changes the sequences that a seed gives.\n" % smaller[key]
                        )
                if not smaller[key]:  # A retry keeps the memory, which another process could otherwise take.
                    torch.cuda.empty_cache()  # Leave room for allocations that bypass PyTorch's cache.
            if not seqs:
                continue
            clocks.model_end()
            for (i, s), seq in zip(rows, seqs):
                results[i][s] = seq
            for i in backbones:
                if i not in written and all(x is not None for x in results[i]):
                    write_fasta(out_paths[i], results[i])
                    print_recovery(out_paths[i], natives[i], results[i])
                    written.add(i)
            clocks.item_done("batch", n_backbones=len(backbones), n_seq=len(seqs))
    for i in range(len(files)):
        if i not in written and all(x is not None for x in results[i]):
            write_fasta(out_paths[i], results[i])
            written.add(i)
    clocks.outputs_written(len(written), len(written) * S)
    clocks.finish(batch=rows_per_forward, inference_mode=True)
    missing = [stems[i] for i in range(len(files)) if i not in written]
    if missing:
        sys.stderr.write(
            "[esm_if1-opt] ERROR: sequences are missing for %d of %d structures, including %s\n"
            % (len(missing), len(files), ", ".join(missing[:10]))
        )
        return 1
    return int(skipped)


def main(argv, route="kit"):
    import argparse
    from . import inputs, lines, outputs

    p = driver_arguments(
        argparse.ArgumentParser(
            prog="python -m esm_if1_opt.kit_design", description="Sample sequences in batches (used by --mode fast)."
        )
    )
    try:
        ns = p.parse_args(list(argv))
        if int(ns.batch) < 1:
            p.error("--batch_size must be >= 1")
        if int(ns.num_samples) < 1:
            p.error("--num-samples must be >= 1")
        if ns.multichain_backbone and ns.chain is None:
            p.error("--multichain-backbone requires --chain to select the chain to design")
        files, stems = inputs.resolve(inputs.input_arg(ns))
        _, paths = outputs.plan(ns.out, ns.outpath, files, stems)
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 2
    except (inputs.InputError, outputs.OutputError) as e:
        sys.stderr.write("[esm_if1-opt] ERROR: %s\n" % e)
        return 2
    # The design command sets `TIMING_ENV`.
    if os.environ.get("ESM_IF1_WEIGHTS") and lines.TIMING_ENV not in os.environ:
        sys.stderr.write(
            "[esm_if1-opt] WARNING: ESM_IF1_WEIGHTS is ignored outside the design command. Loading the checkpoint "
            "from the torch.hub cache instead.\n"
        )
    return run(
        route, files, stems, [paths[s] for s in stems], ns.chain, ns.temperature, ns.num_samples,
        int(ns.batch), int(ns.seed),
        nogpu=bool(ns.nogpu),
        multichain=bool(ns.multichain_backbone),
    )
