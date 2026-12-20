"""Row-block chunking to reduce memory in the row-sharded pair stack (`--n_gpu > 1`).

Results are not bit-identical to upstream because chunking changes reduction order and some
activations are stored in bf16.
"""
