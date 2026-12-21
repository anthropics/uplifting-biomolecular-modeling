# opt_core

This is the library that most kits share, and their setup installs it for you. It has the code behind the `fast`, `exact` and `big` modes. It also has our GPU kernels, including FlashPairformer, which speeds up the pair layers of models like AlphaFold 3. [Our paper](https://doi.org/10.64898/2026.11.29.770035) has the benchmarks.

| Folder | What it has |
|---|---|
| `opt_core/kernels/` | GPU kernels, such as triangle attention and triangle multiplication |
| `opt_core/mem/` | Code that saves GPU memory, or splits one prediction across GPUs |

[INSTALL.md](../../INSTALL.md#gpus) lists the GPUs that the kits support. If you call the kernels yourself, results can be wrong without warning, for example after you change a layer's weights.

## License

Our code is under the [Apache 2.0 license](LICENSE). See also the [third-party notices](THIRD_PARTY_NOTICES.md) and [more credits](ORIGINS.md).
