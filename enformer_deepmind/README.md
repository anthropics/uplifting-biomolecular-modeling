# Enformer (TensorFlow)

This kit speeds up [Enformer](https://github.com/deepmind/deepmind-research/tree/master/enformer), DeepMind's model for predicting gene expression and other genomic tracks from DNA. It works only with the model from TensorFlow Hub.

In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 5.0× faster than the original, not counting startup and most data handling. With other settings or libraries, the original can be faster than this kit. The original can also be faster on short jobs.

There is also a version for [PyTorch](../enformer/README.md).

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an [NVIDIA GPU](../INSTALL.md#gpus) (A100 or newer) with driver 545 or newer. On Blackwell GPUs (B200, RTX 50), try the PyTorch version instead. You can also [install without Docker](STOCK.md#install-without-docker), which is easier if your scripts need extra packages.

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f enformer_deepmind/environment/Dockerfile -t enformer-deepmind-kit:dev .
mkdir -p ~/weights/tfhub
docker run --rm -it --gpus all \
  -v "$HOME/weights/tfhub":/weights -e TFHUB_CACHE_DIR=/weights \
  -v "$PWD":/work -w /work \
  enformer-deepmind-kit:dev bash
```

The shell starts in `/work`, which is this repository. Save your files there, or they are lost when you exit. The first prediction downloads the model (1 GB). After that, the kit runs offline.

## Run

To turn the kit on, put `ENFORMER_DEEPMIND_OPT=exact` before your usual Python command. For a quick test, run the example:

```bash
ENFORMER_DEEPMIND_OPT=exact python enformer_deepmind/examples/predict.py
```

It should print `ACTIVE`, and then a mean of about 0.695.

To save predictions for your own sequences, create this script:

```bash
cat > enformer_tf.py <<'EOF'
import sys
import numpy as np, tensorflow as tf, tensorflow_hub as hub

model = hub.load("https://tfhub.dev/deepmind/enformer/1").model
for path in sys.argv[1:]:
    sequence = "".join(line.strip() for line in open(path) if line[0] != ">")
    one_hot = np.array(list(sequence.upper()))[:, None] == np.array(list("ACGT"))
    y = model.predict_on_batch(np.array([one_hot], np.float32))
    np.save(path + ".npy", y["human"].numpy()[0])
EOF
```

Give it one or more FASTA files, each with one sequence of exactly 393,216 bases. Enformer reads only the middle half. To cut a sequence from [the human genome](https://storage.googleapis.com/seqnn-share/helper/dependencies/hg38.ml.fa.gz), unzip it and use samtools outside the container, as in `samtools faidx hg38.ml.fa chr1:143381322-143774537 > region.fa`.

```bash
ENFORMER_DEEPMIND_OPT=exact python enformer_tf.py region.fa
```

This writes `region.fa.npy`, an array of 896 bins by 5,313 [human tracks](https://raw.githubusercontent.com/calico/basenji/master/manuscripts/cross2020/targets_human.txt). Each track is the predicted signal of one experiment, on its own scale. The bins cover the middle 114,688 bases of the sequence.

## Modes

Choose one with `ENFORMER_DEEPMIND_OPT`. In a notebook, run `import enformer_deepmind_opt; enformer_deepmind_opt.enable()` for `exact`, and its `disable()` for `off`.

| Mode | What it does |
|---|---|
| `exact` | Runs faster than the original, and should [give the same output](STOCK.md#reproducing-the-original) |
| `off` (default) | Runs the original model, on TensorFlow 2.17 instead of 2.5 |

## Notes

- You get no speedup inside your own `tf.function` or `tf.GradientTape`, or with inputs that aren't `float32`. Those calls run the original code, as do calls that use XLA or mixed precision, or turn off TF32. Gradients aren't validated on a GPU.
- On a GPU, pass at most 14 sequences per call.
- TensorFlow's `Unable to register` errors at startup are harmless.

## License

Our code and Enformer's code are under the Apache 2.0 license (see the [third-party notices](THIRD_PARTY_NOTICES.md)). DeepMind sets the terms for [the weights](https://tfhub.dev/deepmind/enformer/1).
