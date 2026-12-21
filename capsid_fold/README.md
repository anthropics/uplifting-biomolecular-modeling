# Whole AAV capsids and larger shells

These scripts predict a whole 60-chain adeno-associated virus (AAV) capsid on one GPU. You can also rerun five larger shells from our paper. For any other shell, use [ShellFold](../shell_fold/README.md).

The main script, `fold_fast.py`, runs OpenFold3-p2 on a few neighboring chains at a time, with its original weights but fewer sampling steps. Early in sampling, the chains are held in preset, symmetric positions.

## Results

These are from [our paper](https://doi.org/10.64898/2026.11.29.770035). This code gives about the same results, except where noted.

In one try each, `fold_fast.py` predicted 30 of 34 whole AAV capsids within 3 Å RMSD with `--template`, and 26 without (28 with this code). The template supplies the fold and interfaces from five chains of a predicted AAV2 capsid.

- Your results may be worse, depending on the seed and the multiple sequence alignment (MSA).
- These 34 aren't a held-out test. We tuned the methods on AAV2, and chose some settings using all 34. The models may also have seen most of them in training.
- If a closely related AAV has been solved, its structure is usually more accurate than our prediction.

The rest of these results are for the [slower methods](#slower-methods-and-larger-shells).

| Command | AAV capsids within 3 Å, of 34 | This code's time on an H100 |
|---|---|---|
| `fold.py --model openfold3 --template` | 30 (12 without the template) | 1 hour |
| `fold.py --model openbind0 --template` | 28 (5 without the template) | 1 hour |
| `fold.py --model esmfold2` | 26 | 6 minutes |
| `shells/fold_shell.py` (not ShellFold) | 27 | 16 minutes |

With this code, OpenBind-0 gets 29 (12 without the template). ESMFold2's results can vary between runs, and `fold_shell.py` can do worse with ColabFold's MSAs.

| Larger shell | Target | Chains | RMSD |
|---|---|---|---|
| Hepatitis B core | `6HTX` | 240 | 2.3 Å |
| Enterovirus D68 | `9C3J` | 180 | 6.2 Å |
| Picobirnavirus | `9EQW` | 120 | 3.2 Å |
| Encapsulin | `9I8E` | 240 | 2.4 Å |
| Encapsulin with cargo peptides | `9BC8_cargo` | 480 | 4.4 Å |

This code came within 0.3 Å of these RMSDs, and takes 10 to 40 minutes for each. Another seed can give a clearly worse RMSD. A sixth target, a complex of AAV9 and its receptor, failed. We tuned the method on each of these shells, so expect worse results on a new one.

## Install

You need x86-64 Linux, [Docker with GPU support](../INSTALL.md#docker), 64 GB of RAM, and an 80 GB H100 with driver 580 or newer.

From the top of this repository, build the [OpenFold3](../openfold3/README.md) and [ColabFold](../colabfold/README.md) images:

```bash
docker build -f openfold3/environment/Dockerfile -t openfold3-kit:dev .
docker build -f colabfold/environment/Dockerfile -t colabfold-kit:dev .
```

## Fold an AAV capsid

The example is AAV2 (PDB 1LP3). First build its MSA. **This sends the sequence to the public ColabFold server.** To keep a sequence private, skip this step and make the MSA locally, for example with [`colabfold_search`](https://github.com/sokrypton/ColabFold) and its databases.

```bash
awk -F'\t' '$1 == "AAV2" {print ">" $2 "\n" $5}' capsid_fold/data/capsids.tsv > capsid_fold/capsids.fasta
docker run --rm --gpus all -v "$PWD/capsid_fold":/work -w /work colabfold-kit:dev \
  colabfold_batch capsids.fasta msas --msa-only --host-url https://api.colabfold.com
```

Then start the OpenFold3 container:

```bash
docker run --rm -it --gpus all --shm-size 32g \
  -v /weights/openfold3:/weights/openfold3 \
  -e OPENFOLD3_CKPT=/weights/openfold3/of3-p2-155k.pt \
  -v "$PWD/capsid_fold":/kit/capsid_fold \
  openfold3-kit:dev bash
```

In it, download the weights (2.3 GB, needed only once), and fold:

```bash
bash run.sh install --weights /weights/openfold3
cd /kit/capsid_fold
python fold_fast.py --template --msa msas/1LP3.a3m --out out
```

This takes about 3 minutes, and writes `capsid_fold/out/1LP3.cif`. Keep `--out` in `capsid_fold/`, or the results are deleted when you exit the container. Use a folder that only you can write to.

Two `falling back` messages are expected, since some small layers run the original code. The script tries up to three times to get chains that pack as they do in AAV2, and warns if the result looks wrong. To try again, add `--seed 1` and use a new `--out` folder.

## Your own AAV

Instead of running `awk`, save your VP3 or VP1 sequence in `capsid_fold/capsids.fasta`, with a header like `>mine`. Rerun the ColabFold step outside the container, and then fold with `--msa msas/mine.a3m`. The script removes the disordered N-terminus, and writes `out/mine.cif`. Inserted peptides are placed poorly, and can make the shell the wrong size.

Give each new sequence a new header. Otherwise, ColabFold reuses the old MSA, and you fold the old sequence.

Your own MSA can be any A3M file in `capsid_fold/` with your sequence first and then its homologs.

## Compare with a solved structure

In the same container, install and run the scorer, which prints the RMSD:

```bash
python -m venv .venv && .venv/bin/pip install -r score/requirements.lock
.venv/bin/python score/score_shell.py out/1LP3.cif --entry score/1LP3_minimal.cif
```

We got 1.2 Å for the example, and count a prediction within 3 Å as a success. A failed capsid's RMSD can differ from the paper's.

For your own AAV, download the closest PDB entry, such as [7MTG.cif](https://files.rcsb.org/download/7MTG.cif) for AAV9. Save it in `capsid_fold/`, and pass it as `--entry`. Some entries are a few percent larger than others, so also check the scaled RMSD.

## Limitations

- The symmetry and the chains' positions are given, so a prediction doesn't show that a sequence assembles.
- The structures are unrelaxed and have no pLDDT. A wrong one doesn't always get a warning.
- `fold_fast.py` and `fold.py` are only known to work for AAV.

## Slower methods and larger shells

These are mainly for reproducing the paper. For [OpenBind-0](../openfold3_ob0/README.md#setup) or [ESMFold2](../esmfold2/README.md#setup), first follow that kit's Docker setup from the top of this repository, with `-v "$PWD/capsid_fold":/kit/capsid_fold` added after `docker run`.

Each command below writes its result to `chosen.cif` in the `--out` folder. Ignore the other samples and the confidences in `window/`. `fold.py` also saves the Cα positions at every sampling step, as `trajectory_<seed>.npy` (up to about 150 MB).

In the OpenFold3 container, either of these scripts folds AAV2. The first prints nothing for about 15 minutes. The second also folds AAV's close relatives if you remove the disordered N-terminus, but fails on most other shells.

```bash
cd /kit/capsid_fold
python fold.py --model openfold3 --template --msa msas/1LP3.a3m --out out/1LP3
python shells/fold_shell.py --msa msas/1LP3.a3m --out out/1LP3_six
```

Or, in the ESMFold2 container:

```bash
cd /kit/capsid_fold
python fold.py --model esmfold2 --weights /weights/esmfold2 --msa msas/1LP3.a3m --out out/1LP3_esmfold2
```

The five larger shells run in the OpenFold3 container. Each comes with its MSAs and predicted chain positions, and those positions largely decide the result.

```bash
cd /kit/capsid_fold
python shells/fold_shell.py --target shells/targets/6HTX.json --out out/6HTX
```

## License

This code is under the Apache 2.0 license. The models and the included MSAs keep [their own terms](THIRD_PARTY_NOTICES.md), including ESMFold2's [acceptable use policy](https://biohub.org/acceptable-use-policy/).
