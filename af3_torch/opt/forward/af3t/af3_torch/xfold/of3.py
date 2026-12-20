"""Flag for OpenFold3 weights converted to the AF3 haiku layout.

Follows sokrypton/alphafold3 `global_config.of3_weights`. Set `OF3` before building the model:

    from xfold import of3; of3.OF3 = True

Mirrors the 7 code-path differences of the JAX fork (model.py, modules.py, evoformer.py,
atom_cross_attention.py, diffusion_head.py x2, diffusion_transformer.py).
"""
OF3 = False
