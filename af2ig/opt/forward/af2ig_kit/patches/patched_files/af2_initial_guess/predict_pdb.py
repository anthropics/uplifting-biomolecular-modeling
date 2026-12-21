#!/usr/bin/env python
# From dl_binder_design's af2_initial_guess/predict.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-12): reads and writes
# PDB files without PyRosetta, builds missing atoms, and adds options for speed and memory.
"""Run AlphaFold2 initial guess on a directory of PDB files, without PyRosetta.

Predicts and scores structures as in af2_initial_guess/predict.py (dl_binder_design, Bennett et al.
2023), though some optimization flags change numerics slightly. The first chain is the binder and
later chains are the target. Residues are taken in file order. Missing O, CB and target side-chain
atoms are built from ideal geometry. There is no Rosetta license needed or used.
"""

import os
import sys
import time

T_PROC0 = time.time()

import json
import glob
import uuid
import argparse
import collections
import functools
import itertools
import threading

import numpy as np

script_dir = os.path.dirname(os.path.realpath(__file__))
# Import the vendored alphafold, not a pip-installed copy.
if sys.path[0] != script_dir:
    sys.path.insert(0, script_dir)

from timeit import default_timer as timer

import jax
from Bio.Data import PDBData

from alphafold.common import residue_constants
from alphafold.common import protein
from alphafold.common import confidence
from alphafold.data import pipeline
from alphafold.model import data
from alphafold.model import config
from alphafold.model import model

import af2_util

T_IMPORTS = time.time()

assert os.path.dirname(os.path.realpath(model.__file__)).startswith(script_dir), \
    f'wrong alphafold package imported: {model.__file__} (expected the vendored copy under {script_dir})'


def range1(size): return range(1, size+1)

#################################
# Parse Arguments
#################################

parser = argparse.ArgumentParser()

# I/O Arguments (same names and defaults as predict.py where they exist).
parser.add_argument( "-pdbdir", type=str, default="", help='The name of a directory of pdbs to run through the model' )
parser.add_argument( "-outpdbdir", type=str, default="outputs", help='The directory to which the output PDB files will be written' )
parser.add_argument( "-runlist", type=str, default='', help="The path of a list of pdb tags to run (default: ''; Run all PDBs)" )
parser.add_argument( "-checkpoint_name", type=str, default='check.point', help="The name of a file where tags which have finished will be written (default: check.point)" )
parser.add_argument( "-scorefilename", type=str, default='out.sc', help="The name of a file where scores will be written (default: out.sc)" )
parser.add_argument( "-maintain_res_numbering", action="store_true", default=False, help='Ignored (kept for compatibility with predict.py). Residues are always read in file order' )

parser.add_argument( "-debug", action="store_true", default=False, help='When active, errors will cause the script to crash and the error message to be printed out (default: False)')

# AF2-Specific Arguments
parser.add_argument( "-max_amide_dist", type=float, default=3.0, help='The maximum distance between an amide bond\'s carbon and nitrogen (default: 3.0)' )
parser.add_argument( "-recycle", type=int, default=3, help='The number of AF2 recycles to perform (default: 3)' )
parser.add_argument( "-no_initial_guess", action="store_true", default=False, help='When active, the model will not use an initial guess (default: False)' )
parser.add_argument( "-force_monomer", action="store_true", default=False, help='When active, the model will predict the structure of a monomer (default: False)' )

parser.add_argument( "-af2_dir", type=str, default=os.path.join(script_dir, 'model_weights'),
                     help='Directory that contains params/params_model_1_ptm.npz (default: <this dir>/model_weights, as predict.py)' )
parser.add_argument( "-timers", type=str, default='', help='The name of a JSONL file where timings for each design will be written (default: none)' )
parser.add_argument( "-sort_by_length", action="store_true", default=False, help='Process inputs sorted by total length instead of by file name' )

parser.add_argument( "-device_params", action="store_true", default=False, help='L1: copy the weights to the GPU once instead of for each design' )
parser.add_argument( "-host_outputs", action="store_true", default=False, help='L6: copy the model outputs from the GPU in one transfer' )
parser.add_argument( "-precompile", type=int, default=0, metavar='N', help='L7: compile the model for up to N input lengths in parallel' )
parser.add_argument( "-program_cache", type=str, default='', help='L13: directory in which to cache compiled models' )
parser.add_argument( "-flash_attn", action="store_true", default=False, help='L8: use flash attention in Attention layers with a pair bias (changes results slightly)' )
parser.add_argument( "-fused_triattn", action="store_true", default=False, help='L10: use fused kernels for TriangleAttention (changes results slightly)' )
parser.add_argument( "-fused_trimul", action="store_true", default=False, help='L11: use fused kernels for TriangleMultiplication (changes results slightly)' )
parser.add_argument( "-opm_reassoc", action="store_true", default=False, help='L12: reorder the sums in OuterProductMean to do less work (changes results slightly)' )
parser.add_argument( "-subbatch", type=int, default=0, help='L9: rows per chunk in Attention and Transition layers (changes results slightly). 0 keeps the original value of 4' )
parser.add_argument( "-tmpl_pointwise_sub", type=int, default=0, help='L18: rows per chunk in template attention (changes results slightly). 0 keeps the original value of 128' )
parser.add_argument( "-prefetch", type=int, default=0, metavar='N', help='L15: read and featurize the next N inputs while a design runs' )
parser.add_argument( "-overlap_output", type=int, default=0, metavar='N', help='L16: write outputs in a background thread, with at most N designs waiting' )
parser.add_argument( "-fast", action="store_true", default=False, help='Shorthand for -host_outputs -device_params -sort_by_length (does not change results)' )
parser.add_argument( "-trimul_chunk", type=str, default='', help='ROWS:MIN_RESIDUES. Compute TriangleMultiplication in chunks of ROWS rows for inputs with at least MIN_RESIDUES residues (changes results slightly)' )

args = parser.parse_args()
VERBOSE = os.environ.get('MODEL_OPT_VERBOSE') == '1'
status = print if VERBOSE else lambda *_, **__: None
if args.fast:
    args.device_params = True; args.host_outputs = True; args.sort_by_length = True
SUBBATCH = None
if args.subbatch:
    from af2ig_opt import subbatch as SUBBATCH
    _sb = SUBBATCH.setup(args.subbatch)
    status(f"subbatch: {_sb['rows']} rows per Attention/Transition chunk (stock {_sb['stock_rows']}; {_sb['policy']})")

FLASH_ATTN = None
if args.flash_attn:
    from af2ig_opt import flash_attn as FLASH_ATTN
    _probe = FLASH_ATTN.setup()
    status(f"flash_attn: kernel {FLASH_ATTN.census()['impl']} origin={FLASH_ATTN.census()['origin']} jax={_probe.get('jax')} tested={_probe.get('tested')} min_tokens={_probe.get('min_tokens')} scope={'all' if _probe.get('all_calls') else 'pair_bias'}")
FUSED_TRIATTN = None
if args.fused_triattn:
    from af2ig_opt import triattn as FUSED_TRIATTN
    _tprobe = FUSED_TRIATTN.setup()
    status(f"fused_triattn: block {FUSED_TRIATTN.IMPL} origin=core jax={_tprobe.get('jax')} cc={_tprobe.get('cc')} tiles={_tprobe.get('tiles')} precision={_tprobe.get('precision')} key_mask={_tprobe.get('key_mask')}")
FUSED_TRIMUL = None
if args.fused_trimul:
    from af2ig_opt import fused_trimul as FUSED_TRIMUL
    _mprobe = FUSED_TRIMUL.setup()
    status(f"fused_trimul: block {FUSED_TRIMUL.IMPL} origin=core jax={_mprobe.get('jax')} cc={_mprobe.get('cc')} tiles={_mprobe.get('tiles')} precision={_mprobe.get('precision')}")
OPM = None
if args.opm_reassoc:
    from af2ig_opt import opm as OPM
    _oprobe = OPM.setup()
    status(f"opm_reassoc: impl {OPM.IMPL} origin=kit jax={_oprobe.get('jax')} backend={_oprobe.get('backend')} matmul_precision={_oprobe.get('matmul_precision')} dtype={_oprobe.get('dtype')}")
PAIRSTACK = None
if args.trimul_chunk:
    # Patch TriangleMultiplication before the model runner is built.
    from af2ig_opt import pairstack as PAIRSTACK
    _ps = PAIRSTACK.install(trimul=PAIRSTACK.parse_trimul(args.trimul_chunk))
    status(f"pairstack: trimul_chunk={_ps['trimul_chunk']}")

PREFETCHLIB = None
PREFETCH = None
WRITER = None
if args.prefetch > 0 or args.overlap_output > 0:
    from af2ig_opt import prefetch as PREFETCHLIB
PRECOMP = None
PROGLIB = None
PROGRAMS = None
if args.precompile > 0 or args.program_cache:
    from af2ig_opt import programs as PROGLIB
PRECOMPLIB = None
if args.precompile > 0:
    from af2ig_opt import precompile as PRECOMPLIB

def _census_snapshot():
    # Return the trace-time kernel counters of the enabled optimizations.
    snap = {}
    if FLASH_ATTN is not None: snap['flash_attn'] = FLASH_ATTN.census()
    if FUSED_TRIATTN is not None: snap['fused_triattn'] = FUSED_TRIATTN.census()
    if FUSED_TRIMUL is not None: snap['fused_trimul'] = FUSED_TRIMUL.census()
    if OPM is not None: snap['opm_reassoc'] = OPM.census()
    return snap

def _census_replay(census, L, key):
    # Add the kernel counts saved with a loaded program to this process's counters.
    adapters = {'flash_attn': FLASH_ATTN, 'fused_triattn': FUSED_TRIATTN, 'fused_trimul': FUSED_TRIMUL, 'opm_reassoc': OPM}
    for kind, c in (census or {}).items():
        ad = adapters.get(kind)
        if ad is None: continue
        led = ad._ledger()
        for reason, n in (c.get('fallback_by') or {}).items():
            for _ in range(int(n)): led.fallback(reason)
        for _ in range(int(c.get('served') or 0)): led.serve(f'replayed:L{L}')
    status(f'program_cache: program {key} (L={L}) loaded; trace-time kernel census replayed: ' + ', '.join(f"{k}: served {v.get('served')} fallback {v.get('fallback')}" for k, v in (census or {}).items()))

if args.program_cache:
    _plocal = None  # If set, programs are neither loaded from nor saved to the cache.
    if FUSED_TRIATTN is not None and getattr(FUSED_TRIATTN, 'bridge_on', lambda: False)():
        _plocal = (getattr(FUSED_TRIATTN, 'process_local_word', None) or (lambda: getattr(FUSED_TRIATTN, 'PROCESS_LOCAL', 'triattn_xla_ffi_specs')))()
    PROGRAMS = PROGLIB.Store(args.program_cache, vars(args), script_dir, census_snapshot=_census_snapshot, census_replay=_census_replay, process_local=_plocal)
    if _plocal: status(f'program_cache: process-local programs ({_plocal}): the L10 bridge launches through FFI specs registered at trace time in this process — programs are traced here, not loaded or stored')
    _pp = PROGRAMS.probe()
    status(f"program_cache: dir {_pp['dir']} key {_pp['static_key'][:16]} (code files {_pp['n_code_files']}, jax {_pp['jax']}, device {_pp['device']}, keyed in {_pp['t_key']} s) entries={_pp['entries']}")

class Timers:
    def __init__(self, path):
        self.path = path
        if path:
            d = os.path.dirname(os.path.abspath(path))
            os.makedirs(d, exist_ok=True)
    _lock = threading.Lock()  # The output writer thread also appends records.
    def emit(self, kind, **kw):
        if not self.path: return
        kw.update(kind=kind, t=time.time(), pid=os.getpid())
        with Timers._lock, open(self.path, 'a') as f:
            f.write(json.dumps(kw, default=str) + '\n')

timers = Timers(args.timers)

def are_target_copies(models):
    """Return whether only the first MODEL has the binder, and no two MODELs' targets overlap."""
    models = [model for model in models if "\nATOM" in "\n" + model]
    if len(models) < 2:
        return False
    cas = [[l for l in model.split("\n") if l[:4] == "ATOM" and l[12:16] == ' CA '] for model in models]
    if not all(cas) or any(l[21] == cas[0][0][21] for later in cas[1:] for l in later):
        return False
    xyz = [np.array([[float(l[i:i + 8]) for i in (30, 38, 46)] for l in lines if l[21] != cas[0][0][21]]) for lines in cas]
    return not any((np.linalg.norm(b - atom, axis=1) < 3).any() for a, b in itertools.combinations(xyz, 2) for atom in a)


def split_chromophores(lines):
    """Yield the atom lines, with each chromophore (as in GFP) replaced by three glycines."""
    for _, residue in itertools.groupby((l for l in lines if l.startswith(("ATOM", "HETATM"))), lambda l: l[17:27]):
        residue = list(residue)
        atoms = {l[12:16].strip(): l for l in residue if l[:6] == "HETATM" and l[16:17] in (' ', 'A')}
        if atoms.keys() >= {'CA1', 'CA2', 'CA3'} and 'CA' not in atoms:
            atoms = {'N1': atoms.get('N'), 'C3': atoms.get('C'), 'O3': atoms.get('O'), **atoms}
            residue = [f"{l[:12]} {name:<4}GLY{l[20:]}" for i in '123' if atoms.get('N' + i) for name in ('N', 'CA', 'C', 'O') if (l := atoms.get(name + i))]
        yield from residue


@functools.lru_cache(None)
def warn_once(text):
    print(f"WARNING: {text}", file=sys.stderr)


def atom_records(fn):
    """Yield (residue key, line) for ATOM records and modified residues within chains."""
    joined = lambda a, b: a and b and a[-1][21] == b[0][21] and int(b[0][22:26]) - int(a[-1][22:26]) in (0, 1)
    apart = lambda a, b: sum((float(a[i:i + 8]) - float(b[i:i + 8])) ** 2 for i in (30, 38, 46)) > 2 ** 2
    jumps = lambda lines: sum(a[0] != b[0] or int(b[1:]) - int(a[1:]) != 1 for a, b in itertools.pairwise(dict.fromkeys(l[21:26] for l in lines if l[22:26].strip(' -').isdigit())))
    with open(fn) as fh:
        models = fh.read().split("\nEND")
    for model in ["\n".join(models)] if are_target_copies(models) else models:
        # The backbone of an unknown HETATM amino acid is read as glycine.
        as_glycine = lambda l: l[:6] == "HETATM" and l[12:16] in (' N  ', ' CA ', ' C  ', ' O  ') and l[17:20] != 'HOH' and l[17:20] not in AMINO_ACIDS
        lines = [l[:17] + 'GLY' + l[20:] if as_glycine(l) else l for l in split_chromophores(model.split("\n"))] if "HETATM" in model else model.split("\n")
        lines = [l for l in lines if (l[:4] == "ATOM" or (l[:6] == "HETATM" and l[17:20] in AMINO_ACIDS)) and l[16] in (' ', 'A')]
        # HETATM amino acids can be free ligands, so all but the common modified residues need a
        # path of peptide bonds to an ATOM residue.
        bonded = set()
        if "HETATM" in model:
            residues = [{l[12:16].strip(): l for l in residue} for _, residue in itertools.groupby(lines, lambda l: l[17:27])]
            bonds = [(a['C'], b['N']) for a, b in zip(residues, residues[1:]) if a.keys() & b.keys() >= {'N', 'CA', 'C'} and 'H' in a['C'][0] + b['N'][0]]
            for c, n in bonds + bonds[::-1]:
                if c[21] == n[21] and any(l[:4] == "ATOM" or l[17:27] in bonded for l in (c, n)) and not apart(c, n):
                    bonded |= {c[17:27], n[17:27]}
            lines = [l for l in lines if l[:4] == "ATOM" or l[17:20] in COMMON_MODIFIED or l[17:27] in bonded]
        runs = [list(run) for _, run in itertools.groupby(lines, lambda l: l[0] + l[21])]
        lines = [l for before, run, after in zip([None] + runs, runs, runs[1:] + [None]) for l in run if l[:4] == "ATOM" or joined(before, run) or joined(run, after) or l[17:27] in bonded]
        chains = [chain for chain, _ in itertools.groupby(l[21] for l in lines if l[12:16] == ' CA ')]
        if chains and chains[0] in chains[1:]:
            raise Exception(f"{fn}: the binder's chain ID ({chains[0]}) appears again after another chain. Keep the binder's residues together, and use different IDs for the other chains")
        atoms, uses = collections.defaultdict(dict), collections.Counter()
        # Skip hydrogens, which may be out of order. Keep them if any line has an insertion code, or if
        # the residue numbers jump much less with them, since they can then give the true order.
        heavy = [l for l in lines if l[12:16].lstrip(' 123')[:1] != 'H']
        coded = any(l[26:27].strip() for l in lines)
        if displaced := not coded and 0 < len(heavy) < len(lines) and heavy[0][21] == lines[0][21] and (n := jumps(heavy)) > 2 and n - jumps(lines) >= 2:
            warn_once(f"the heavy atoms in {fn} seem out of order, so residues follow the hydrogens' order. Check the predicted sequence.")
        for l in lines if coded or displaced else heavy:
            key, name = (l[21], l[22:27]), l[12:16].strip()
            # Start a new residue when a residue number is reused.
            if name in ('N', 'CA') and atoms[key].keys() >= {'N', 'CA', 'C'} and apart(l, atoms[key][name]):
                atoms[key], uses[key] = {}, uses[key] + 1
            atoms[key][name] = l
            yield (*key, uses[key]), l


STANDARD_RESIDUES = {**residue_constants.restype_3to1, **dict.fromkeys(('HID', 'HIE', 'HIP', 'HSD', 'HSE', 'HSP'), 'H'), 'CYX': 'C', 'CYM': 'C', 'ASH': 'D', 'GLH': 'E', 'LYN': 'K'}
MODIFIED_RESIDUES = {name: aa for name, aa in PDBData.protein_letters_3to1_extended.items() if name not in STANDARD_RESIDUES}
# Common modified residues need no peptide bond, which a cropped file may lack.
COMMON_MODIFIED = 'ALY CAS CGU CME CSD CSO CSS CSX FME HIC HYP KCX LLP M3L MLY MLZ MSE OCS PCA PTR SEP SMC TPO TYS YCM'.split()
AMINO_ACIDS = STANDARD_RESIDUES | MODIFIED_RESIDUES


def read_pdb_structure(fn):
    """Return (seq, chain_lengths, positions [L, 37, 3], mask [L, 37]) from a PDB file.

    Atom parsing mirrors af2_util.af2_get_atom_positions.
    """
    residues = collections.OrderedDict()
    for key, l in atom_records(fn):
        if key not in residues:
            residues[key] = [l[17:20], []]
        residues[key][1].append((l[12:16].strip(), [float(l[30:38]), float(l[38:46]), float(l[46:54])]))

    num_res = len(residues)
    all_positions = np.zeros([num_res, residue_constants.atom_type_num, 3])
    all_positions_mask = np.zeros([num_res, residue_constants.atom_type_num], dtype=np.int64)

    seq = []
    chain_lengths = collections.OrderedDict()
    for idx, (key, (resname, atoms)) in enumerate(residues.items()):
        chain_lengths[key[0]] = chain_lengths.get(key[0], 0) + 1
        seq.append(AMINO_ACIDS.get(resname, 'X'))

        # Stage in float32 before copying, as af2_util does.
        pos = np.zeros([residue_constants.atom_type_num, 3], dtype=np.float32)
        mask = np.zeros([residue_constants.atom_type_num], dtype=np.float32)
        for atom_name, xyz in atoms:
            atom_name = 'CD1' if (resname, atom_name) == ('ILE', 'CD') else atom_name
            if atom_name in residue_constants.atom_order.keys():
                pos[residue_constants.atom_order[atom_name]] = xyz
                mask[residue_constants.atom_order[atom_name]] = 1.0
            elif atom_name.upper() == 'SE' and resname == 'MSE':
                # Put the coordinates of the selenium atom in the sulphur column.
                pos[residue_constants.atom_order['SD']] = xyz
                mask[residue_constants.atom_order['SD']] = 1.0
        if resname in MODIFIED_RESIDUES:
            mask[:36] *= residue_constants.restype_atom37_mask[residue_constants.restype_order[seq[-1]], :36]
            pos[mask == 0] = 0
        all_positions[idx] = pos
        all_positions_mask[idx] = mask

    return ''.join(seq), list(chain_lengths.values()), all_positions, all_positions_mask


def residues_left_out(fn):
    """Count modified residues dropped or read as unmodified, except MSE residues that are kept."""
    count = lambda lines: sum(l[12:17] in (' CA  ', ' CA A', ' CA1 ', ' CA1A') and l[17:20].strip() != 'CA' for l in lines if l[:6] == 'HETATM' or (l[:4] == 'ATOM' and l[17:20] in MODIFIED_RESIDUES))
    with open(fn) as fh:
        in_file = count(fh)
    return in_file and in_file - count(l for _, l in atom_records(fn) if l[17:20] == 'MSE')


def has_bad_atoms(positions, mask, binderlen):
    """Return whether any residue lacks N, CA or C, or has misplaced atoms."""
    distance = np.linalg.norm(positions - positions[:, 1:2], axis=-1)
    unread = distance[:binderlen if binderlen >= 0 else None, 5:]
    unread[unread < 1] = 1  # The model ignores binder side chains past CB, so don't flag them for overlapping the CA.
    fine = (mask == 0) | (distance >= 1) & (distance <= 10)
    return not (mask[:, :3].all() and np.delete(fine, 1, axis=1).all())


@functools.lru_cache(None)
def ideal_residues(kind):
    """Return [rotamers, 37, 3] ideal atom positions of a residue type in its backbone frame.

    Don't use the returned O positions.
    """
    # Chi angles to try for a missing side chain, likeliest first. Keep this order, since scoring
    # prefers earlier entries.
    rotamers = {'A': [()], 'C': [(-60,), (180,), (60,)], 'S': [(60,), (-60,), (180,)], 'T': [(-60,), (60,)], 'V': [(180,), (-60,), (60,)], 'P': [(30, -30), (-30, 30)],
                'I': [(-60, 180), (-60, -60), (60, 180)], 'L': [(-60, 180), (180, 60)], 'DN': [(-60, -30), (180, 0), (60, 0)], 'FHY': [(-60, -90), (180, 90), (60, -90)],
                'W': [(-60, 90), (180, -90), (180, 90), (60, -90)], 'EQ': [(-60, 180, 0), (180, 180, 0), (-60, -60, -30)], 'M': [(-60, -60, -60), (-60, 180, 60), (180, 180, 60)],
                'KR': [(-60, 180, 180, 180), (180, 180, 180, 180), (-60, -60, 180, 180)]}
    rc = residue_constants
    forms, = (chis for letters, chis in rotamers.items() if rc.restypes[kind] in letters)
    residues = np.array([rc.restype_atom37_rigid_group_positions[kind]] * len(forms), float)
    for atoms, chis in zip(residues, np.radians(forms)):
        frame = np.eye(4)
        for group, (c, s) in enumerate(zip(np.cos(chis), np.sin(chis)), 4):
            frame = frame @ rc.restype_rigid_group_default_frame[kind, group] @ [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]]
            moved = rc.restype_atom37_to_rigid_group[kind] == group
            atoms[moved] = atoms[moved] @ frame[:3, :3].T + frame[:3, 3]
    return residues


def build_side_chains(seq, positions, mask, target_start):
    """Add missing O atoms, CB atoms and the target's side chains in place."""
    # Atom 36 is OXT, not a side-chain atom, so leave it out of `past_cb`.
    rc, (N, CA, C, CB, O), past_cb = residue_constants, range(5), slice(5, 36)
    at_origin = (mask > 0) & ~positions.any(-1)
    at_origin[:, [N, CA, C, O]] = False
    if at_origin.sum() > 1:  # (0, 0, 0) marks an unplaced atom, but a single one may be real.
        mask[at_origin] = 0
    # Without O, the model ignores all of a residue's angles.
    for i in np.flatnonzero((mask[:-1, O] == 0) & mask[:-1, CA] & mask[:-1, C] & mask[1:, N]):
        bonds = positions[i, C] - [positions[i, CA], positions[i + 1, N]]
        lengths = np.linalg.norm(bonds, axis=1)
        if lengths.max() < 2 and np.cross(*bonds).any():
            away = (1 / lengths) @ bonds
            positions[i, O], mask[i, O] = positions[i, C] + 1.23 * away / np.linalg.norm(away), 1
    kinds = [rc.restype_order.get(aa, 0) for aa in seq]
    wanted = rc.restype_atom37_mask[kinds] > 0
    wanted[:target_start, past_cb] = False
    missing, choices = wanted & (mask == 0), {}
    for i in np.flatnonzero((missing[:, CB] | missing[:, past_cb].any(1)) & mask[:, :CB].all(1)):
        chis = ([rc.atom_order[name] for name in chi] for chi in rc.chi_angles_atoms[rc.restype_1to3[rc.restypes[kinds[i]]]])
        *_, a, b, c = [(N, CA, C), *itertools.takewhile(lambda chi: mask[i, chi].all(), chis)][-1]
        atoms = np.concatenate([ideal_residues(kinds[i]), positions[i, None]])
        x = atoms[:, c] - atoms[:, b]
        z = np.cross(x, atoms[:, a] - atoms[:, b])
        if z[-1].any():
            axes = np.stack([v / np.linalg.norm(v, axis=1, keepdims=True) for v in (x, np.cross(z, x), z)], 1)
            choices[i] = ((atoms - atoms[:, [b]]) @ axes.swapaxes(1, 2) @ axes[-1])[:-1] + positions[i, b]
            if missing[i, CB]:
                positions[i, CB], mask[i, CB] = choices[i][0, CB], 1
    given = mask > 0
    for i in filter(missing[:, past_cb].any(1).__getitem__, choices):
        new = past_cb.start + np.flatnonzero(missing[i, past_cb])
        near = given & (np.linalg.norm(positions[:, CA] - positions[i, CA], axis=1) < 14)[:, None]
        near[i, :CB + 1] = False
        overlap = np.maximum(3.7 - np.linalg.norm(choices[i][:, new, None] - positions[near], axis=-1), 0)
        # Pick the rotamer that best avoids clashes and fits the backbone, favoring likelier ones.
        best = np.argmin((overlap ** 2).sum((1, 2)) + ((choices[i][:, N] - positions[i, N]) ** 2).sum(1) + 0.3 * np.arange(len(overlap)))
        positions[i, new], mask[i, new] = choices[i][best, new], 1


def write_pdb(fn, aatype, atom_positions, atom_mask, binderlen, plddt):
    """Write heavy atoms to a PDB file, as in alphafold.common.protein.to_pdb.

    Chain A is the binder or monomer, chain B the target, and B-factors hold pLDDT.
    """
    restypes = residue_constants.restypes + ['X']
    res_1to3 = lambda r: residue_constants.restype_1to3.get(restypes[r], 'UNK')
    atom_types = residue_constants.atom_types

    pdb_lines = []
    atom_index = 1
    L = aatype.shape[0]
    chain_of = lambda i: 'A' if (binderlen < 0 or i < binderlen) else 'B'
    for i in range(L):
        res_name_3 = res_1to3(aatype[i])
        chain_id = chain_of(i)
        for atom_name, pos, mask in zip(atom_types, atom_positions[i], atom_mask[i]):
            if mask < 0.5:
                continue
            record_type = 'ATOM'
            name = atom_name if len(atom_name) == 4 else f' {atom_name}'
            alt_loc = ''
            insertion_code = ''
            occupancy = 1.00
            element = atom_name[0]  # Protein supports only C, N, O, S, this works.
            charge = ''
            atom_line = (f'{record_type:<6}{atom_index:>5} {name:<4}{alt_loc:>1}'
                         f'{res_name_3:>3} {chain_id:>1}'
                         f'{i + 1:>4}{insertion_code:>1}   '
                         f'{pos[0]:>8.3f}{pos[1]:>8.3f}{pos[2]:>8.3f}'
                         f'{occupancy:>6.2f}{plddt[i]:>6.2f}          '
                         f'{element:>2}{charge:>2}')
            pdb_lines.append(atom_line)
            atom_index += 1
        if i == L - 1 or chain_of(i + 1) != chain_id:
            # Close the chain.
            chain_end = 'TER'
            chain_termination_line = (
                f'{chain_end:<6}{atom_index:>5}      {res_1to3(aatype[i]):>3} '
                f'{chain_id:>1}{i + 1:>4}')
            pdb_lines.append(chain_termination_line)
            atom_index += 1
    pdb_lines.append('END')
    pdb_lines.append('')
    with open(fn, 'w') as f:
        f.write('\n'.join(pdb_lines))


class FeatureHolder():
    '''
    This is a struct which holds the features for a single structure being run through the model
    '''

    def __init__(self, seq, all_atom_positions, all_atom_masks, monomer, binderlen, tag):
        self.tag    = tag
        self.outtag = self.tag + '_af2pred'

        self.seq       = seq
        self.binderlen = binderlen
        self.monomer   = monomer

        # Pre model features
        self.initial_all_atom_positions = all_atom_positions
        self.initial_all_atom_masks = all_atom_masks

        # Post model features
        self.plddt_array = None
        self.score_dict  = None


class AF2_runner():
    '''
    This class handles generating features, running the model, and parsing outputs
    (adapted from predict.py's AF2_runner)
    '''

    def __init__(self, args, struct_manager):

        self.max_amide_dist = args.max_amide_dist

        # For timing
        self.t0 = None

        self.struct_manager = struct_manager

        # Other models may be run but their weights will also need to be downloaded
        self.model_name = "model_1_ptm"

        model_config = config.model_config(self.model_name)
        model_config.data.eval.num_ensemble = 1

        model_config.data.common.num_recycle = args.recycle
        model_config.model.num_recycle = args.recycle

        model_config.model.embeddings_and_evoformer.initial_guess = False if args.no_initial_guess else True

        model_config.data.common.max_extra_msa = 5
        model_config.data.eval.max_msa_clusters = 5

        params_dir = args.af2_dir

        t = time.time()
        model_params = data.get_model_haiku_params(model_name=self.model_name, data_dir=params_dir)
        timers.emit('params_loaded', dt=time.time() - t, params_dir=params_dir)

        if SUBBATCH is not None:
            model_config.model.global_config.subbatch_size = SUBBATCH.rows()
        if args.tmpl_pointwise_sub:
            model_config.model.embeddings_and_evoformer.template.subbatch_size = int(args.tmpl_pointwise_sub)
            status(f"tmpl_pointwise_sub: template.subbatch_size={int(args.tmpl_pointwise_sub)} (stock 128)")
            timers.emit('tmpl_pointwise_sub', value=int(args.tmpl_pointwise_sub), stock_value=128)
        if FLASH_ATTN is not None:
            model_config.model.global_config.use_flash_attention = True
        self.model_config = model_config

        self.model_runner = model.RunModel(model_config, model_params)
        if args.device_params:
            # Upload the weights to the GPU once, not per design.
            t = time.time()
            self.model_runner.params = jax.device_put(self.model_runner.params)
            timers.emit('params_on_device', dt=time.time() - t)

        self.seen_lengths = set()
        self.prepared = {}
        self.programs = {}
        self.programs_lock = threading.Lock()

    def model_program(self, model_args, L):
        # Return (compiled program, timing record). The record is None if the program was already in memory.
        # Wait only for this length's background compile.
        if PRECOMP is not None and L in PRECOMP and threading.current_thread().name.split('_')[0] != 'precompile':
            _, waited = PRECOMP.wait(L)
            _precompile_emit()
            if waited >= 0.5:
                print(f'precompile: waited {waited:.1f} s for length {L}')
        sig = PROGLIB.signature(model_args)
        with self.programs_lock:
            fn = self.programs.get(sig)
        if fn is not None:
            return fn, None
        if PROGRAMS is not None:
            fn, rec = PROGRAMS.program(self.model_runner.apply, model_args, sig, L)
        else:
            fn, rec = PROGLIB.aot_compile(self.model_runner.apply, model_args)
        with self.programs_lock:
            fn = self.programs.setdefault(sig, fn)
        return fn, rec

    def featurize(self, feat_holder):

        initial_guess = af2_util.parse_initial_guess(feat_holder.initial_all_atom_positions)

        # Determine which residues to template
        if feat_holder.monomer:
            # For monomers predict all residues
            feat_holder.residue_mask = [False for i in range(len(feat_holder.seq))]
        else:
            # For interfaces fix the target and predict the binder
            feat_holder.residue_mask = [int(i) > feat_holder.binderlen for i in range(len(feat_holder.seq))]

        template_dict = af2_util.generate_template_features(
                                                            feat_holder.seq,
                                                            feat_holder.initial_all_atom_positions,
                                                            feat_holder.initial_all_atom_masks,
                                                            feat_holder.residue_mask
                                                           )
        # Gather features
        feature_dict = {
            **pipeline.make_sequence_features(sequence=feat_holder.seq,
                                            description="none",
                                            num_res=len(feat_holder.seq)),
            **pipeline.make_msa_features(msas=[[feat_holder.seq]],
                                        deletion_matrices=[[[0]*len(feat_holder.seq)]]),
            **template_dict
        }

        if feat_holder.monomer:
            breaks = []
        else:
            breaks = af2_util.check_residue_distances(
                            feat_holder.initial_all_atom_positions,
                            feat_holder.initial_all_atom_masks,
                            self.max_amide_dist
                        )
            # Also find breaks at residues missing N or C, using CA-CA distance. CA-CA is about 2.5
            # A longer than C-N, hence the offset.
            has, ca = feat_holder.initial_all_atom_masks[:, :3] > 0, feat_holder.initial_all_atom_positions[:, 1]
            pairs = has[:-1] & has[1:]
            breaks += list(1 + np.flatnonzero(pairs[:, 1] & ~pairs.all(1) & (np.linalg.norm(np.diff(ca, axis=0), axis=1) > self.max_amide_dist + 2.5)))

        feature_dict['residue_index'] = af2_util.insert_truncations(feature_dict['residue_index'], breaks)

        t = time.time()
        feature_dict = self.model_runner.process_features(feature_dict, random_seed=0)
        feat_holder.t_tf = time.time() - t

        return feature_dict, initial_guess

    def generate_scoredict(self, feat_holder, confidences, rmsds) -> None:
        '''
        Collect the confidence values, slicing them to the binder and target regions
        then add the parsed scores to the score_dict
        '''

        binderlen = feat_holder.binderlen

        plddt_array = confidences['plddt']
        plddt = np.mean( plddt_array )

        if feat_holder.monomer:
            plddt_binder = np.mean( plddt_array )
            plddt_target = float('nan')
        else:
            plddt_binder = np.mean( plddt_array[:binderlen] )
            plddt_target = np.mean( plddt_array[binderlen:] )

        pae = confidences['predicted_aligned_error']

        if feat_holder.monomer:
            pae_binder = np.mean( pae )
            pae_target = float('nan')
            pae_interaction_total = float('nan')
        else:
            pae_interaction1 = np.mean( pae[:binderlen,binderlen:] )
            pae_interaction2 = np.mean( pae[binderlen:,:binderlen] )
            pae_binder = np.mean( pae[:binderlen,:binderlen] )
            pae_target = np.mean( pae[binderlen:,binderlen:] )
            pae_interaction_total = ( pae_interaction1 + pae_interaction2 ) / 2

        time_ = timer() - feat_holder.t0  # Not self.t0, which may belong to a later design with -overlap_output.

        score_dict = {
                "plddt_total" : plddt,
                "plddt_binder" : plddt_binder,
                "plddt_target" : plddt_target,
                "pae_binder" : pae_binder,
                "pae_target" : pae_target,
                "pae_interaction" : pae_interaction_total,
                "binder_aligned_rmsd": rmsds['binder_aligned_rmsd'],
                "target_aligned_rmsd": rmsds['target_aligned_rmsd'],
                "time" : time_
        }

        # Store this in the feature holder for later use
        feat_holder.score_dict = score_dict

        # If we ever want to write strings to the score file we can do it here
        string_dict = None

        self.struct_manager.record_scores(feat_holder.outtag, score_dict, string_dict)

        print(score_dict)
        print(f"Tag: {feat_holder.outtag} reported success in {time_} seconds")

    def process_output(self, feat_holder, feature_dict, prediction_result) -> None:
        '''
        Take the AF2 output, parse the confidence scores from this and register the scores in the score file
        Also write out the structure
        '''

        # First extract the structure and confidence scores from the prediction result

        structure_module = prediction_result['structure_module']
        this_protein = protein.Protein(
            aatype=feature_dict['aatype'][0],
            atom_positions=structure_module['final_atom_positions'][...],
            atom_mask=structure_module['final_atom_mask'][...],
            residue_index=feature_dict['residue_index'][0] + 1,
            b_factors=np.zeros_like(structure_module['final_atom_mask'][...]) )

        confidences = {}
        confidences['distogram'] = prediction_result['distogram']
        confidences['plddt'] = confidence.compute_plddt(
                prediction_result['predicted_lddt']['logits'][...])
        if 'predicted_aligned_error' in prediction_result:
            confidences.update(confidence.compute_predicted_aligned_error(
                prediction_result['predicted_aligned_error']['logits'][...],
                prediction_result['predicted_aligned_error']['breaks'][...]))

        feat_holder.plddt_array = confidences['plddt']

        # Now we can finally write the scores and the predicted structure to disk
        self.generate_scoredict(feat_holder, confidences, feat_holder.rmsds or self.calculate_rmsds(feat_holder, this_protein.atom_positions))
        self.struct_manager.dump_structure(feat_holder, this_protein, confidences)

    def calculate_rmsds(self, feat_holder, pred_for_rmsd):
        """Return the binder- and target-aligned RMSDs.

        Runs mostly in float32 on the GPU if `pred_for_rmsd` is a JAX array, else in NumPy.
        """
        target_mask = np.zeros(len(feat_holder.seq), dtype=bool)
        target_mask[feat_holder.binderlen:] = True  # For a monomer binderlen is -1, as in predict.py.

        return af2_util.calculate_rmsds(
            feat_holder.initial_all_atom_positions,
            pred_for_rmsd,
            target_mask
        )

    def prepare_struct(self, tag):
        """Read a PDB file and build the model inputs. May run on a worker thread."""
        t_start = time.time()
        seq, all_atom_positions, all_atom_masks, monomer, binderlen, usetag = self.struct_manager.load_structure(tag)
        t_loaded = time.time()
        feat_holder = FeatureHolder(seq, all_atom_positions, all_atom_masks, monomer, binderlen, usetag)
        feat_holder.left_out = residues_left_out(tag)
        print(f'Processing struct with tag: {feat_holder.tag}')
        feature_dict, initial_guess = self.featurize(feat_holder)
        t_feat = time.time()
        feat_holder.t_load = t_loaded - t_start
        feat_holder.t_feat = t_feat - t_loaded
        return feat_holder, feature_dict, initial_guess

    def process_struct(self, tag) -> None:

        # Start the timer
        self.t0 = timer()
        t_start = time.time()

        pre = self.prepared.pop(tag, None)
        t_prefetch_wait = None
        if pre is not None:
            # Already featurized by the precompile pass.
            feat_holder, feature_dict, initial_guess = pre
        elif PREFETCH is not None:
            # Errors from the prefetch worker are re-raised here.
            pre, t_prefetch_wait = PREFETCH.take(tag)
            if pre is None:
                # Not prefetched, so featurize here.
                pre = self.prepared.pop(tag, None) or self.prepare_struct(tag)
            feat_holder, feature_dict, initial_guess = pre
        else:
            feat_holder, feature_dict, initial_guess = self.prepare_struct(tag)
        feat_holder.t_prefetch_wait = t_prefetch_wait
        usetag, binderlen, monomer = feat_holder.tag, feat_holder.binderlen, feat_holder.monomer
        t_feat = time.time()

        L = len(feat_holder.seq)
        new_shape = L not in self.seen_lengths
        self.seen_lengths.add(L)

        # Run model
        start = timer()
        print(f'Running {self.model_name}')

        model_args = (self.model_runner.params, jax.random.PRNGKey(0), feature_dict, initial_guess)
        prog_rec = None
        if PROGLIB is not None:
            # Same as apply(), but can reuse a precompiled or cached program.
            prog_fn, prog_rec = self.model_program(model_args, L)
            prediction_result = prog_fn(*model_args)
        else:
            prediction_result = self.model_runner.apply(*model_args)
        # Block so that the model timing is accurate.
        jax.tree_util.tree_map(lambda x: x.block_until_ready(), prediction_result)
        dev_final_atom_positions = prediction_result['structure_module']['final_atom_positions']
        if args.host_outputs or WRITER is not None:  # The output writer thread needs NumPy arrays.
            # Copy all outputs to the host in one transfer. Except in `fast` and `big`, the RMSDs
            # use the GPU copy of the positions to match upstream's precision.
            prediction_result = jax.device_get(prediction_result)
        t_model = time.time()

        print(f'Tag: {feat_holder.tag} finished AF2 prediction in {timer() - start} seconds')

        # `fast` and `big` compute RMSDs later, in the output step.
        # Other modes compute them here because the output writer thread must not use the GPU.
        feat_holder.rmsds = None if os.environ.get('AF2IG_OPT_TIER') in ('fast', 'big') else self.calculate_rmsds(feat_holder, dev_final_atom_positions)
        feat_holder.t0 = self.t0

        if WRITER is not None:
            # Run the output step and checkpoint on the writer thread, in order.
            t_submit = time.time()
            def _output_job():
                self._finish_struct(feat_holder, feature_dict, prediction_result, prog_rec, new_shape, L, usetag, binderlen, monomer, t_start, t_feat, t_model, t_submit)
            WRITER.submit(usetag, _output_job, always=lambda: self.struct_manager.record_checkpoint(usetag))
            return
        self._finish_struct(feat_holder, feature_dict, prediction_result, prog_rec, new_shape, L, usetag, binderlen, monomer, t_start, t_feat, t_model, None)

    def _finish_struct(self, feat_holder, feature_dict, prediction_result, prog_rec, new_shape, L, usetag, binderlen, monomer, t_start, t_feat, t_model, t_submit):
        """Write a design's outputs and timer records. May run on the writer thread."""
        t_out0 = time.time()
        # Process outputs
        self.process_output(feat_holder, feature_dict, prediction_result)
        t_out = time.time()

        if prog_rec is not None:
            timers.emit('program', tag=usetag, **prog_rec)
        if FLASH_ATTN is not None and new_shape:
            timers.emit('flash_attn', L_compiled=L, **FLASH_ATTN.census())
        if FUSED_TRIATTN is not None and new_shape:
            timers.emit('fused_triattn', L_compiled=L, **FUSED_TRIATTN.census())
        if FUSED_TRIMUL is not None and new_shape:
            timers.emit('fused_trimul', L_compiled=L, **FUSED_TRIMUL.census())
        if OPM is not None and new_shape:
            timers.emit('opm_reassoc', L_compiled=L, **OPM.census())
        if PAIRSTACK is not None and new_shape:
            timers.emit('pairstack', L_compiled=L, **PAIRSTACK.census())
        if SUBBATCH is not None and new_shape:
            timers.emit('subbatch', L_compiled=L, **SUBBATCH.record(L))
        timers.emit('design', tag=usetag, L=L, L_compiled=L, binderlen=binderlen, monomer=monomer, new_shape=new_shape,
                    t_load=feat_holder.t_load, t_feat=feat_holder.t_feat, t_tf=feat_holder.t_tf,
                    t_wait_inputs=t_feat - t_start, t_model=t_model - t_feat, t_output=t_out - t_out0, t_total=t_out - t_start,
                    t_prefetch_wait=getattr(feat_holder, 't_prefetch_wait', None),
                    t_main=(t_submit or t_out) - t_start, t_output_lag=(t_out0 - t_submit) if t_submit else None, output_overlapped=t_submit is not None,
                    unknown_residues=feat_holder.seq.count('X'), residues_left_out=feat_holder.left_out,
                    bad_atoms=has_bad_atoms(feat_holder.initial_all_atom_positions, feat_holder.initial_all_atom_masks, feat_holder.binderlen),
                    pae_interaction=float(feat_holder.score_dict['pae_interaction']),
                    plddt_total=float(feat_holder.score_dict['plddt_total']), peak_bytes_in_use=_peak_bytes_in_use())


class StructManager():
    """This class handles all of the input and output for the AF2 model, with predict.py's checkpointing."""

    def __init__(self, args):
        self.args = args

        self.score_fn = args.scorefilename
        self.force_monomer = args.force_monomer

        assert args.pdbdir != '', 'predict_pdb.py needs -pdbdir (silent files require PyRosetta and are not supported by this front end)'

        self.pdbdir    = args.pdbdir
        self.outpdbdir = args.outpdbdir

        self.struct_iterator = sorted(glob.glob(os.path.join(args.pdbdir, '*.pdb')))

        # Parse the runlist and determine which structures to process
        if args.runlist != '':
            with open(args.runlist, 'r') as f:
                self.runlist = set([line.strip() for line in f])

                # Filter the struct iterator to only include those in the runlist
                self.struct_iterator = [struct for struct in self.struct_iterator if '.'.join(os.path.basename(struct).split('.')[:-1]) in self.runlist]

                print(f'After filtering by runlist, {len(self.struct_iterator)} structures remain')

        if args.sort_by_length:
            def nres(fn):
                try:
                    with open(fn) as fh:
                        return sum(l[:4] == 'ATOM' and l[12:16].strip() == 'CA' for l in fh)
                except (OSError, UnicodeError):
                    return 0
            self.struct_iterator = sorted(self.struct_iterator, key=lambda fn: (nres(fn), fn))

        # Setup checkpointing
        self.chkfn = args.checkpoint_name
        self.finished_structs = set()

        if os.path.isfile(self.chkfn):
            with open(self.chkfn, 'r') as f:
                for line in f:
                    self.finished_structs.add(line.strip())

    def record_checkpoint(self, tag):
        '''
        Record the fact that this tag has been processed.
        Write this tag to the list of finished structs
        '''
        with open(self.chkfn, 'a') as f:
            f.write(f'{tag}\n')

    def iterate(self):
        '''
        Iterate over the pdb directory and run the model on each structure
        '''

        # Iterate over the structs and for each, check that the struct has not already been processed
        for struct in self.struct_iterator:
            tag = '.'.join(os.path.basename(struct).split('.')[:-1])

            if tag in self.finished_structs:
                print(f'{tag} has already been processed. Skipping')
                continue

            yield struct

    def record_scores(self, tag, score_dict, string_dict):
        '''
        Record the scores for this structure to the score file.
        '''

        # Check whether the score file exists
        write_header = False
        if not os.path.isfile(self.score_fn):
            write_header = True

        af2_util.add2scorefile(tag, self.score_fn, write_header, score_dict, string_dict)

    def dump_structure(self, feat_holder, this_protein, confidences):
        """Write the predicted structure as a PDB file, with pLDDT as B-factor."""
        if not os.path.exists(self.outpdbdir):
            os.makedirs(self.outpdbdir, exist_ok=True)

        pdbfile = os.path.join(self.outpdbdir, feat_holder.outtag + '.pdb')
        write_pdb(pdbfile, this_protein.aatype, this_protein.atom_positions, this_protein.atom_mask,
                  -1 if feat_holder.monomer else feat_holder.binderlen, feat_holder.plddt_array)


    def load_structure(self, fn):
        """Load a PDB file. The first chain is the binder, later chains the target."""
        usetag = '.'.join(os.path.basename(fn).split('.')[:-1])

        seq, chain_lengths, all_atom_positions, all_atom_masks = read_pdb_structure(fn)

        if len(chain_lengths) < 1:
            raise Exception( f"Structure {fn} is empty. This is not supported by this script." )

        elif len(chain_lengths) == 1:
            monomer   = True
            binderlen = -1

        else:
            if len(chain_lengths) > 2:
                print( f"Structure {usetag} has {len(chain_lengths)} chains. The first ({chain_lengths[0]} residues) is the binder, and the others are the target." )
            if self.force_monomer:
                print( "/" * 60 )
                print( f"Structure {usetag} has several chains. But force_monomer is set to True. Treating as monomer.")
                print( f"I am going to assume that the first chain is the binder and that is the chain I will predict")
                print( "/" * 60 )

                monomer   = True
                n = chain_lengths[0]
                seq = seq[:n]
                all_atom_positions = all_atom_positions[:n]
                all_atom_masks = all_atom_masks[:n]
                binderlen = -1
            else:
                monomer   = False
                binderlen = chain_lengths[0]

        build_side_chains(seq, all_atom_positions, all_atom_masks, len(seq) if monomer else binderlen)
        return seq, all_atom_positions, all_atom_masks, monomer, binderlen, usetag

####################
####### Main #######
####################

def _peak_bytes_in_use():
    """Return the allocator's peak bytes in use on the first device, or None.

    The peak is cumulative over the process, since JAX cannot reset it.
    """
    try:
        stats = jax.local_devices()[0].memory_stats() or {}
    except Exception:
        return None
    v = stats.get('peak_bytes_in_use')
    return None if v is None else int(v)

device = jax.default_backend()
if device == 'gpu':
    print('/' * 60)
    print('/' * 60)
    print('Found GPU and will use it to run AF2')
    print('/' * 60)
    print('/' * 60)
    print('\n')
else:
    print('/' * 60)
    print('/' * 60)
    print('WARNING! No GPU detected running AF2 on CPU')
    print('/' * 60)
    print('/' * 60)
    print('\n')

timers.emit('proc_start', t_proc0=T_PROC0, t_imports=T_IMPORTS - T_PROC0, argv=sys.argv, jax=jax.__version__,
            backend=device, devices=[str(d) for d in jax.devices()], alphafold_file=model.__file__,
            env={k: os.environ.get(k) for k in ('XLA_FLAGS', 'XLA_PYTHON_CLIENT_MEM_FRACTION', 'XLA_PYTHON_CLIENT_PREALLOCATE',
                                                'TF_FORCE_UNIFIED_MEMORY', 'JAX_PLATFORMS', 'CUDA_VISIBLE_DEVICES', 'NVIDIA_TF32_OVERRIDE')})

t = time.time()
struct_manager = StructManager(args)
af2_runner     = AF2_runner(args, struct_manager)
timers.emit('runner_ready', dt=time.time() - t, t_since_proc0=time.time() - T_PROC0, n_inputs=len(struct_manager.struct_iterator))

def precompile_shapes(paths, num_threads):
    """Compile one model program per distinct input length in the background.

    The featurized inputs are kept for the main loop.
    """
    import concurrent.futures
    from opt_core.oom import is_oom
    t0 = time.time()
    reps = {}
    for pth in paths:
        try:
            seq, chl, _, _ = read_pdb_structure(pth)
            L = len(seq) if (len(chl) > 1 and not args.force_monomer) else chl[0]
        except Exception as e:
            if is_oom(e): raise
            print(f'precompile: skipping {pth}: {e!r}'); continue
        if L not in reps: reps[L] = pth
    todo = list(reps.items())  # Keep the input order so the first design's length compiles first.
    print(f'precompile: {len(todo)} distinct compiled lengths over {len(paths)} inputs: {[l for l, _ in todo]} with {num_threads} threads')
    prepared = []
    def _featurize(L, pth):
        try:
            item = af2_runner.prepare_struct(pth)
            af2_runner.prepared[pth] = item  # Keep the inputs so each is featurized once.
            prepared.append((L, pth, item)); return item
        except Exception as e:
            if is_oom(e): raise
            print(f'precompile: featurization failed for {pth}: {e!r}'); return None
    key0 = jax.random.PRNGKey(0)      # created in the main thread because it uses the GPU. The other threads only need its shape and dtype
    def _compile(item):
        L, (pth, (fh, feat, ig)) = item
        t = time.time()
        # Compile ahead of time without running a forward pass.
        _, rec = af2_runner.model_program((af2_runner.model_runner.params, key0, feat, ig), L)
        af2_runner.seen_lengths.add(L)
        return rec
    # Compile the first length alone, then the rest in the background. Each design waits only for its own length.
    global PRECOMP
    bg = PRECOMPLIB.background_threads(num_threads)
    PRECOMP = PRECOMPLIB.Streaming(_compile, threads=bg)
    PRECOMP.t_enter = t0; PRECOMP.requested = num_threads; PRECOMP.host_cpus = PRECOMPLIB.host_cpus()
    started = False
    for L, pth in todo:
        item = _featurize(L, pth)
        if item is None: continue
        if not started:
            PRECOMP.start([(L, (pth, item))]); started = True
        else:
            PRECOMP.add_rest([(L, (pth, item))])
    if not started:
        PRECOMP.start([])
    PRECOMP.close()
    if prepared: print(f'precompile: starting with length {prepared[0][0]}. Any other lengths will be prepared in the background, up to {bg} at a time.')

_PRECOMP_EMIT_LOCK = threading.Lock()
def _precompile_emit():
    if PRECOMP is None: return
    with _PRECOMP_EMIT_LOCK:
        for L, dt, rec, exc in PRECOMP.drain():
            if exc is not None:
                print(f'precompile: length {L} FAILED after {dt:.1f} s: {exc!r}. Designs of this length will fail.')
                timers.emit('precompile_shape', L_compiled=L, dt=dt, source='failed', err=repr(exc)); continue
            print(f"precompile: length {L} ready in {dt:.1f} s ({'loaded from cache' if (rec or {}).get('source') == 'loaded' else 'compiled'})")
            timers.emit('precompile_shape', L_compiled=L, dt=dt, source=(rec or {}).get('source', 'memory'), ready_at=PRECOMP.ready_at.get(L), began_at=PRECOMP.began_at.get(L))
            if rec is not None:
                timers.emit('program', tag=None, **rec)
            if FLASH_ATTN is not None:
                timers.emit('flash_attn', L_compiled=L, **FLASH_ATTN.census())
            if FUSED_TRIATTN is not None:
                timers.emit('fused_triattn', L_compiled=L, **FUSED_TRIATTN.census())
            if FUSED_TRIMUL is not None:
                timers.emit('fused_trimul', L_compiled=L, **FUSED_TRIMUL.census())
            if OPM is not None:
                timers.emit('opm_reassoc', L_compiled=L, **OPM.census())
            if PAIRSTACK is not None:
                timers.emit('pairstack', L_compiled=L, **PAIRSTACK.census())
            if SUBBATCH is not None:
                timers.emit('subbatch', L_compiled=L, **SUBBATCH.record(L))

def precompile_finish():
    if PRECOMP is None: return
    summ = PRECOMP.finish()
    _precompile_emit()
    dt_all = (summ.get('dt_all') or 0.0) + (PRECOMP.t0 - PRECOMP.t_enter if PRECOMP.t0 else 0.0)
    timers.emit('precompile_done', n_shapes=summ.get('n'), threads=summ.get('threads'), requested=getattr(PRECOMP, 'requested', None), host_cpus=getattr(PRECOMP, 'host_cpus', None), dt=dt_all, dt_first=summ.get('dt_first'), hold_s=summ.get('hold_s'), streaming=1, order=summ.get('order'), failed=summ.get('failed'))
    print(f"precompile: done in {dt_all:.1f} s" + (f" (errors: {summ['failed']})" if summ.get('failed') else ''))

if args.precompile > 0:
    precompile_shapes(list(struct_manager.iterate()), args.precompile)

if args.prefetch > 0:
    # Start prefetching after the precompile pass has featurized its inputs.
    _todo = list(struct_manager.iterate())
    try:
        # Featurize on the CPU device so the worker does not wait behind the model running on the GPU.
        _PREFETCH_CPU = jax.devices('cpu')[0]
    except Exception:  # No CPU backend, so featurize on the default device.
        _PREFETCH_CPU = None
    def _prepare_ahead(tag):
        if _PREFETCH_CPU is None:
            return af2_runner.prepare_struct(tag)
        with jax.default_device(_PREFETCH_CPU):
            feat_holder, feature_dict, initial_guess = af2_runner.prepare_struct(tag)
        return feat_holder, feature_dict, np.asarray(initial_guess)
    PREFETCH = PREFETCHLIB.Prefetcher(_prepare_ahead, _todo, depth=args.prefetch, skip=lambda p: p in af2_runner.prepared,
                                      info={'offdevice': _PREFETCH_CPU is not None})
    status(f"prefetch: {PREFETCHLIB.IMPL} depth={args.prefetch} workers=1 offdevice={_PREFETCH_CPU is not None} inputs={len(_todo)} (already featurized by the precompile pass: {len(af2_runner.prepared)})")

if PREFETCHLIB is not None and args.overlap_output > 0:
    def _output_failed(tag, exc):
        print( "Struct with tag %s failed in its output step with error: %s"%( tag, type(exc) ) )
        timers.emit('failed', tag=tag, err=repr(exc))
    WRITER = PREFETCHLIB.OutputWriter(depth=args.overlap_output, on_error=_output_failed)
    status(f"overlap_output: thread_writer depth={args.overlap_output}")

n_done = 0

def _run_one(pdb):
    if args.debug: af2_runner.process_struct(pdb)

    else: # When not in debug mode the script will continue to run even when some structures fail
        t0 = timer()

        try: af2_runner.process_struct(pdb)

        except KeyboardInterrupt: sys.exit( "Script killed by Control+C, exiting" )

        except:
            if WRITER is not None:
                # Wait for earlier designs' outputs and checkpoints to be written before recording this failure.
                WRITER.drain()
            seconds = int(timer() - t0)
            print( "Struct with tag %s failed in %i seconds with error: %s"%( pdb, seconds, sys.exc_info()[0] ) )
            timers.emit('failed', tag=pdb, err=repr(sys.exc_info()[1]))

    # We are done with one pdb, record that we finished
    tagbase = '.'.join(os.path.basename(pdb).split('.')[:-1])
    if WRITER is not None and WRITER.submitted(tagbase):
        return  # The writer records the checkpoint after writing the outputs.
    struct_manager.record_checkpoint(tagbase)

for pdb in struct_manager.iterate():
    _run_one(pdb)
    n_done += 1
    if n_done == 1 and PRECOMP is not None:  # Let the other lengths compile once the first design is written.
        if WRITER is not None:
            WRITER.drain()
        PRECOMP.release()
        print(f'precompile: first design done after {time.time() - T_PROC0:.1f} s. Preparing any remaining lengths in the background.')

precompile_finish()

if WRITER is not None:
    # Flush queued outputs before writing the final timer records.
    _ow = WRITER.close()
    timers.emit('output_writer', **_ow)
    status(PREFETCHLIB.writer_line(_ow), file=sys.stderr, flush=True)
if PREFETCH is not None:
    _pf = PREFETCH.close()
    timers.emit('prefetch', **_pf)
    status(PREFETCHLIB.line(_pf), file=sys.stderr, flush=True)

if FLASH_ATTN is not None:
    timers.emit('flash_attn', L_compiled=None, final=True, **FLASH_ATTN.census())
    if VERBOSE: FLASH_ATTN.emit()
if FUSED_TRIATTN is not None:
    timers.emit('fused_triattn', L_compiled=None, final=True, **FUSED_TRIATTN.census())
    if VERBOSE: FUSED_TRIATTN.emit()
if FUSED_TRIMUL is not None:
    timers.emit('fused_trimul', L_compiled=None, final=True, **FUSED_TRIMUL.census())
    if VERBOSE: FUSED_TRIMUL.emit()
if OPM is not None:
    timers.emit('opm_reassoc', L_compiled=None, final=True, **OPM.census())
    if VERBOSE: OPM.emit()
if PAIRSTACK is not None:
    timers.emit('pairstack', L_compiled=None, final=True, **PAIRSTACK.census())
    if VERBOSE: PAIRSTACK.print_lines()
if PROGRAMS is not None:
    timers.emit('program_store', **PROGRAMS.census())
    status(PROGLIB.line(PROGRAMS), file=sys.stderr, flush=True)
timers.emit('proc_end', n_done=n_done, t_since_proc0=time.time() - T_PROC0)
