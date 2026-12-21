# Shared libraries

The models in this repository share these libraries. Each model's install sets up the ones that it needs.

| Folder | What it is |
|---|---|
| [`opt_core`](opt_core/README.md) | GPU kernels, and the code behind the `fast`, `exact` and `big` modes |
| `mps_packing` | A script that the RFdiffusion kit can use to run several jobs on one GPU |

## License

Our code is under the [Apache 2.0 license](../LICENSE). For the parts that derive from other projects, see the [third-party notices](opt_core/THIRD_PARTY_NOTICES.md).
