# GPN-Star example

`variants.parquet` has eight hg38 variants, with the columns `chrom`, `pos` (1-based), `ref` and `alt`. The MSA in `msa/` covers only those eight. For your own variants, [download the full MSA](../README.md#your-own-inputs).

## Origins

<details>
<summary>How this MSA was made</summary>

`msa/100/all.zarr/` — a sparse zarr (v2) directory store: the root and per-chromosome metadata files of the public 100-vertebrate
alignment store plus ONLY the 8 chunk files the eight 128-bp windows touch, every byte copied verbatim (nothing re-encoded). Source:
Hugging Face dataset songlab/multiz100way, file 99.zarr.zip (dataset card: license mit; alignment origin: UCSC hg38 multiz100way).
Recipe: read the zip's central directory with HTTP range requests, select the chunk entries covering each window from the array's chunk
grid (512 rows per chunk), fetch those entries by range, write them under the same keys. Total 0.14 MiB.

</details>
