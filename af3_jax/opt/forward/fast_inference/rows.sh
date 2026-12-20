# Command-line flags that af3_jax_opt reads as text without executing this file.
COMMON="--norun_data_pipeline --cache_dir=$CACHE --input_dir=$IN $MODEL"
FAST="--featurisation_workers=3 --featurisation_prefetch=4 --output_writer"
