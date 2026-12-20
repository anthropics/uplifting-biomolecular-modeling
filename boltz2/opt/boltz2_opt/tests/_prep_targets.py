"""Target functions that the zygote tests run in child processes."""

import hashlib
import os
import sys

CALLS = 0


def bump(tag: str, fail: bool = False, die: int = 0, payload=None) -> None:
    global CALLS
    CALLS += 1
    print(f"out tag={tag} pid={os.getpid()} calls={CALLS} payload={payload!r}")
    print(f"err tag={tag}", file=sys.stderr)
    if die:
        os._exit(die)
    if fail:
        raise ValueError(f"boom {tag}")


ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def conformer_digest(smiles: str = ASPIRIN) -> str:
    """Return the sha256 of a conformer for a SMILES ligand.

    Embedding follows compute_3d_conformer from boltz's schema.py. No random seed is set, so the
    result depends on the process's RDKit RNG state.
    """
    from rdkit.Chem import AllChem

    mol = AllChem.AddHs(AllChem.MolFromSmiles(smiles))
    try:
        from boltz.data.parse.schema import compute_3d_conformer

        compute_3d_conformer(mol)
    except ImportError:
        options = AllChem.ETKDGv3()
        options.clearConfs = False
        conf_id = AllChem.EmbedMolecule(mol, options)
        AllChem.UFFOptimizeMolecule(mol, confId=conf_id, maxIters=1000)
    return hashlib.sha256(mol.GetConformer().GetPositions().tobytes()).hexdigest()


def print_conformer_digest(smiles: str = ASPIRIN) -> None:
    print(conformer_digest(smiles))


def read_relative(path: str) -> None:
    """Print the child's cwd and the contents of a relative `path`."""
    print(f"cwd={os.getcwd()} content={open(path).read().strip()}")
