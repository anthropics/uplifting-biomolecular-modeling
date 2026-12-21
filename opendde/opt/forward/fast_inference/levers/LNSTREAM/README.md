# Prebuilt LayerNorm extension

`prebuilt/` contains OpenDDE's fused LayerNorm extension, with the change that [NOTICE](NOTICE) describes.

The kit uses this binary only if it passes its checksum and matches your GPU, OpenDDE's source, and your PyTorch, CUDA and Python versions. Otherwise the kit compiles the extension with `nvcc`.
