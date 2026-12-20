# Enformer (PyTorch)

This kit speeds up [`enformer-pytorch`](https://github.com/lucidrains/enformer-pytorch) 0.8.12, a PyTorch version of DeepMind's model for predicting gene expression and other genomic tracks from DNA.

In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 1.4× faster than the original, not counting startup and most data handling. With other settings, the original can be as fast as this kit. Short jobs can be slower with the kit.

There is also a version for [TensorFlow](../enformer_deepmind/README.md).

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an [NVIDIA GPU](../INSTALL.md#gpus) (A100 or newer) with driver 580 or newer. You can also [install without Docker](STOCK.md#install-without-docker), which is easier if your scripts need extra packages.

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f enformer/environment/Dockerfile -t enformer-kit:dev .
mkdir -p ~/weights/enformer
docker run --rm -it --gpus all \
  -v "$HOME/weights/enformer":/weights -e HF_HUB_CACHE=/weights/hub -e HF_HUB_OFFLINE=1 \
  -v "$PWD":/work -w /work \
  enformer-kit:dev bash
```

The shell starts in `/work`, which is this repository. Save your files there, or they are lost when you exit.

In that shell, download the weights (1 GB). After this, the kit runs offline. To use another checkpoint, download it the same way.

```bash
HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 hf download EleutherAI/enformer-official-rough
```

## Run

To turn the kit on, put `ENFORMER_OPT=exact` before your usual Python command. The first prediction then prints `ACTIVE`.

Paste this to create an example script and its input, a region of human chromosome 1:

```bash
cp enformer/examples/chr1.fa example.fa
cat > enformer_torch.py <<'EOF'
import sys
import numpy as np, torch
from enformer_pytorch import from_pretrained, str_to_one_hot

model = from_pretrained("EleutherAI/enformer-official-rough").cuda().eval()
for path in sys.argv[1:]:
    sequence = "".join(line.strip() for line in open(path) if line[0] != ">")
    with torch.no_grad():
        y = model(str_to_one_hot(sequence).cuda())
    np.save(path + ".npy", y["human"].cpu().numpy())
EOF
```

Then run it:

```bash
ENFORMER_OPT=exact python enformer_torch.py example.fa
```

This writes `example.fa.npy`, an array of 896 bins by 5,313 [human tracks](https://raw.githubusercontent.com/calico/basenji/master/manuscripts/cross2020/targets_human.txt). Each track is the predicted signal of one experiment, on its own scale. The bins cover the middle 114,688 bases of the sequence.

For your own inputs, pass one or more FASTA files, each with one sequence of exactly 196,608 bases. To cut a sequence from [the human genome](https://storage.googleapis.com/seqnn-share/helper/dependencies/hg38.ml.fa.gz), unzip it and use samtools outside the container, as in `samtools faidx hg38.ml.fa chr1:143479626-143676233 > region.fa`.

## Modes

Choose one with `ENFORMER_OPT`. In a notebook, run `import enformer_opt; enformer_opt.enable()` for `exact`, and its `disable()` for `off`.

| Mode | What it does |
|---|---|
| `exact` | Runs faster than the original, and should [give the same output](STOCK.md#reproducing-the-original) |
| `off` (default) | Runs the original code |

## Notes

- Load DeepMind's weights as the example does, or with `Enformer.from_pretrained(folder, use_tf_gamma=True)`. Other ways of loading them can give wrong results without warning, even in `off`. So can calling `.half()`.
- You get no speedup in training mode, or with backward passes, autocast, `torch.compile`, added layers (such as LoRA), hooks in the model's trunk, or direct calls to `model.trunk`. With several GPUs, run one process per GPU.

## License

Our code is under the Apache 2.0 license, `enformer-pytorch` under the MIT license, and DeepMind's weights under CC BY 4.0 (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
