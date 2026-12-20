# ShellFold

ShellFold predicts whole shells (capsids and cages), rings and filaments on one GPU. It needs protein sequences, multiple sequence alignments (MSAs), copy numbers and symmetry, but no template. Check its [limitations](#limitations) first.

ShellFold folds one region at a time, using only our [OpenFold3-p2](../openfold3/README.md) and [ESMFold2](../esmfold2/README.md) kits with the models' original weights. It searches for how the chains pack, often placing them as rigid bodies. It then refolds the asymmetric unit until it matches that packing, and copies it by symmetry.

## Results

These counts are averages over runs on held-out structures (`test_set.tsv`), from [our paper](https://doi.org/10.64898/2026.11.29.770035). "Correct" means that the architecture is roughly right, even if the RMSD is large.

| Test set | Correct | Also within 5 Å RMSD |
|---|---|---|
| 56 shells of up to 282,420 residues | 36 | 21 |
| 40 filaments, as short segments | 15 | 12 |
| 15 rings | 6 | 3 |

Some baselines in the paper did about as well.

This code adds a few refinements, and performs similarly overall. On the same structures, which were no longer held out, it averaged 38 correct shells, 14 filaments and 8 rings. Results vary with the seed, and this code may do worse than the paper on a few targets, such as phage heads. A typical shell takes 19 minutes.

ShellFold also predicted 29 of 34 adeno-associated virus capsids within 3 Å, from trimmed sequences. Those weren't held out.

## Install

You need an 80 GB H100 with no other jobs on it, and driver 580 or newer. You also need x86-64 Linux, curl and [Docker with GPU support](../INSTALL.md#docker). 128 GB of RAM is enough.

Run all commands from the top of this repository. Build the images for ESMFold2, ShellFold and [ColabFold](../colabfold/README.md) (about 20 GB), which can take over an hour:

```bash
docker build -f esmfold2/environment/Dockerfile -t esmfold2-kit:dev .
docker build -f shell_fold/environment/Dockerfile -t shell_fold:dev .
docker build -f colabfold/environment/Dockerfile -t colabfold-kit:dev .
```

Then download the weights (30 GB) to `/weights`. In each new terminal, repeat only the first line.

```bash
in_docker() { docker run --rm --gpus all -v /weights:/weights -v shell_fold:/cache -v "$PWD":/work -w /work shell_fold:dev "$@"; }
in_docker bash /kit/openfold3/run.sh install --weights /weights/openfold3
in_docker bash /kit/esmfold2/run.sh install --weights /weights/esmfold2
```

## Run

The example is a 180-chain carboxysome mini-shell (PDB 8B0Y, used in tuning). First build its MSAs. **This sends the sequences to the public ColabFold server.** To keep sequences private, skip the `docker` command and make the MSAs locally, for example with [`colabfold_search`](https://github.com/sokrypton/ColabFold) and its databases.

```bash
cp -r shell_fold/example 8B0Y
docker run --rm --gpus all -v "$PWD":/work -w /work colabfold-kit:dev \
  colabfold_batch 8B0Y/proteins.fasta 8B0Y --msa-only --host-url https://api.colabfold.com
```

Then fold it. This takes minutes, but a hard target can take over an hour. Use relative paths inside this repository, since results saved elsewhere are deleted with the container.

```bash
in_docker python -m shell_fold 8B0Y/target.json --weights /weights --out 8B0Y/out
```

You can ignore warnings that say `No checkpoint found for ESMC`. A `falling back` message about `trimul_v4` is also expected.

The unrelaxed structure is `8B0Y/out/assembly.cif.gz`. Next to it, `result.json` has a confidence `score` and any warnings. Discard a run whose `weakest_interface` is 0.

In the paper, 95% of shell predictions that scored 0.6 or more were roughly correct, against 44% of the rest. The score is less reliable for rings and filaments, and doesn't confirm the symmetry that you gave. A wrong prediction can score well, so compare several runs, changing `--seed` and `--out`.

To get the RMSD to a solved structure of the same proteins, or to another run:

```bash
curl -fLO https://files.rcsb.org/download/8B0Y.cif
in_docker python -m shell_fold.score 8B0Y/target.json 8B0Y/out/assembly.cif.gz 8B0Y.cif
```

We got 1.6–1.8 Å for the example.

## Your own assembly

Remove tags, disordered ends, receptors and scaffolding proteins. ShellFold's automatic trimming misses most of them, and can cut a real arm or domain.

Repeat [Run](#run), changing `8B0Y` to `mine`. After the `cp`, put your sequences in `proteins.fasta` and `target.json`. List each protein once, with the main one first:

```json
{
  "group": "I",
  "entities": [{"sequence": "MKT...", "msa": "capsid.a3m", "copies": 3}]
}
```

| Key | Value |
|---|---|
| `group` | `I` (icosahedral), `O` (octahedral), `T` (tetrahedral), `H` (helical), or a ring such as `C12` or `D8` |
| `msa` | An A3M file in `./mine` that starts with this sequence. ColabFold names it after the FASTA header. |
| `copies` | This protein's chains per asymmetric unit. For `I`, divide its total by 60. |

You can omit `group` and `copies`, but ShellFold's guess is often wrong, even when the score is high.

These optional keys go next to `group`:

| Key | Value |
|---|---|
| `lattice` | For `I` with 3 or more copies: the T number (guessed by default), or 0 for no lattice |
| `hand` | `laevo` (default) or `dextro` |
| `helix` | For `H`: `{"twist": 22.03, "rise": 1.41, "order": 1, "dyad": false}`, in degrees (positive is right-handed) and Å. `order` is the rotational symmetry around the axis, and `dyad` says whether twofold axes cross it. |

## Limitations

- A prediction doesn't show that a sequence assembles.
- Shells of two or more different proteins usually fail, and so do tubes unless you set `helix`.
- Double rings often fail, and so do proteins with no close relative solved by 2021.
- Shells of over 50,000 residues often fail, and are rarely within 5 Å.
- ShellFold doesn't model nucleic acids, membranes or ligands. It can't build double-layered, 72-pentamer or adenovirus-like shells. Amyloids and designed cages are untested.
- A lattice is sometimes predicted inside out. Lattices above T = 13 or with missing pentamers or hexamers are unreliable.
- Even a correct assembly can be too large or small, or have tangled or misplaced parts. A flexible filament's rise is often too short.
- Disordered ends can get a high pLDDT (the B-factor).
- A procapsid usually comes out in its mature form. Also try `--compact`, and choose between the runs by size, not score.

## Vaults

`vaults/` has inputs for the human vault and three from [Athukoralage et al.](https://doi.org/10.64898/2026.11.04.764334), without the lids at their poles. Compare several seeds, since the caps can fold inward even when the score is high.

```bash
cp -r shell_fold/vaults vaults
docker run --rm --gpus all -v "$PWD":/work -w /work colabfold-kit:dev \
  colabfold_batch vaults/proteins.fasta vaults --msa-only --host-url https://api.colabfold.com
in_docker python -m shell_fold vaults/L05.json --weights /weights --out vaults/L05
```

| Target | Residues | Most confident of five seeds | Cryo-EM |
|---|---|---|---|
| `human` | 5–813 | 5.2 Å RMSD (all five: 3.0–5.2) | PDB 11JB |
| `L05` | 1–801 | 8.3 Å RMSD (all five: 7.3–14.0) | PDB 40LL |
| `L05_plus_2` | 8–908 | 57.5 × 46.9 nm without unresolved loops | 58.5 × 49.4 nm with lids |
| `H_minutum` | 13–712 | 59.1 × 37.3 nm | 62 × 37 nm with lids (thin form) |

These results are from this code, and differ from those in our paper's figure. The vaults weren't held out. The inputs give the number of chains, which we assumed for `H_minutum`. The two halves of `L05_plus_2` were misaligned. L05 is much less accurate if its sequence isn't trimmed.

## License

ShellFold is under the Apache 2.0 license. The code in `third_party/` and the models keep [their own terms](THIRD_PARTY_NOTICES.md), including ESMFold2's [acceptable use policy](https://biohub.org/acceptable-use-policy/).
