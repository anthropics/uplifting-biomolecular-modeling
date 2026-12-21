# Whole vaults from pairs of chains

A vault is a hollow particle made of two rings of the major vault protein, with 39 chains per ring in humans. These scripts build a whole vault from that protein's sequence and the number of chains per ring.

Use them only for a vault's size and shape, since the contacts aren't reliable. [ShellFold](../shell_fold/README.md#vaults) can be more accurate, but it varies much more from run to run.

`fold.py` predicts many pairs of neighboring chains with OpenBind-0, without templates. A pair is usable if its chains are side by side, with unbroken cap helices 8 to 11.5 Å apart. `build.py` fits a symmetric ring to those pairs, and adds the second ring. It aligns the predictions to the solved human vault (PDB 11JB), but only to locate the domains, trim the N-terminus and check the handedness.

## Results

The example below builds the human vault in 20 to 25 minutes. In our runs, its Cα RMSD to 11JB was 5.7 Å over all 78 chains, and 3.7 Å over one ring. Other proteins may do worse, since we developed the method on this vault, and OpenBind-0 may have seen vaults in training.

This is the method behind the models in Fig. S5b-c of Athukoralage et al., [Prokaryotic homologs of the major vault protein form engineerable vault nanocapsules](https://doi.org/10.64898/2026.11.04.764334), although this code may not reproduce them exactly. We ran it on two vaults from that preprint (not blind):

- The phage vault L05 had an RMSD of 7.8 Å to PDB 40LL.
- The *Hyalangium minutum* model was 59 × 37 nm. By cryo-EM, the thin form of that vault is 62 × 37 nm.

## Install

You need Linux, [Docker with GPU support](../INSTALL.md#docker), 64 GB of RAM, and an H100 with driver 580 or newer.

From the top of this repository, build the [OpenBind-0](../openfold3_ob0/README.md) and [ColabFold](../colabfold/README.md) images:

```bash
docker build -f openfold3_ob0/environment/Dockerfile -t openfold3_ob0-kit:dev .
docker build -f colabfold/environment/Dockerfile -t colabfold-kit:dev .
```

## Run

First build a multiple sequence alignment (MSA). **This sends the sequence to the public ColabFold server.** To keep a sequence private, skip this step and make the MSA locally, for example with [`colabfold_search`](https://github.com/sokrypton/ColabFold) and its databases.

```bash
docker run --rm --gpus all -v "$PWD":/work -w /work colabfold-kit:dev \
  colabfold_batch vault_fold/data/human.fasta vault_fold/msas --msa-only --host-url https://api.colabfold.com
```

Then start the OpenBind-0 container:

```bash
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/openfold3_ob0:/weights/openfold3_ob0 \
  -e OPENFOLD3_OB0_CKPT=/weights/openfold3_ob0/of3-ob-2025-06-30-174k.pt \
  -v vault_cache:/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/vault_fold":/kit/vault_fold \
  openfold3_ob0-kit:dev bash
```

In it, download the weights (2.3 GB, needed only once), predict the pairs, build the vault, and compare it with 11JB:

```bash
bash run.sh install --weights /weights/openfold3_ob0
cd /kit/vault_fold
python fold.py --msa msas/human.a3m --max-rows 1024 --pairs 200 --mode fast --out out/pairs
python build.py out/pairs --out out/human
python score.py out/human/shell_39.cif.gz
```

The result is `vault_fold/out/human/shell_39.cif.gz`. Keep `--out` in `vault_fold/`, or the results are deleted when you exit the container. Use a folder that only you can write to.

`--copies` sets the number of chains per ring (39, 45 and 48 by default). For each, `build.py` writes a vault and prints its length and width. `score.py` is for this example only.

## Your own protein

Save its FASTA file in `vault_fold/`, with a header like `>mine`. Rerun ColabFold on it outside the container, and then fold with `--msa msas/mine.a3m`. Your own MSA can be any A3M file in `vault_fold/` with your sequence first and then its homologs.

- Every run needs a new `--out` folder.
- Give each new sequence a new header. Otherwise, ColabFold reuses the old MSA, and you fold the old sequence.
- If you have fewer than 10 usable pairs, run `fold.py` again with `--first-seed 1000`, and give `build.py` both folders.

`build.py` prints four residue numbers (about `5 519 647 802` for the human protein). They are the first residue to keep, the last residue before the shoulder domain, and the start and end of the cap helix (the long helix just after the shoulder, near the C-terminus). If the numbers are printed twice, use the second set.

Wrong numbers can give the wrong length, so check them in any pair from `out/pairs`. If the cap helix is folded in half, it ends after the second half, not at the bend. Don't count the shorter helices after it. You can set the numbers with `--regions`, for example to drop a tag that holds the rings apart.

To repeat our other two vaults, use `data/prokaryotic.fasta`. Build `L05` with `--copies 48`, and `H_minutum` with `--copies 38` (an assumed number) and `--regions 13 430 546 701`.

## Relax (optional)

Relaxing with Amber ff14SB removes most clashes and stretched bonds, but not cis peptides or every backbone outlier. Run this outside the container, with a GPU and Python 3.11 or 3.12.

```bash
cd vault_fold
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
.venv/bin/pip install "openmm[cuda12]==8.6.0"
git clone https://github.com/rlabduke/reference_data && git -C reference_data checkout 5ee6875
.venv/bin/python relax.py out/human/shell_39.cif.gz --out relaxed_39.cif.gz
```

## Limitations

- This method can't tell you how many chains a vault has, or whether your protein forms one.
- The second ring is a flipped copy of the first, so their interface isn't predicted.
- Residues after the cap helix are dropped, so the vault's poles are open.
- A protein that is truncated at its N-terminus can give a vault that is too short.

## License

This code is under the Apache 2.0 license. The code in `src/third_party/` and the models keep their own terms (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
