# TensorRT plugins

This directory holds the TensorRT plugins used by the FlashBEV experiments —
both original to this project.

## `flash_bevpool/` — original (FlashBEV operator)
Author's own TensorRT plugin for the FlashBEV view transformation. Written
directly against TensorRT's native plugin interface, so it is intentionally
minimal: `inference_kernel.{cu,hpp}` (the fused CUDA kernel) and
`inference_plugin.{cpp,hpp}` (the plugin wrapper). Built by
`scripts/build_flashbev_trtplugin.sh`. Used for the Table 6 deployment results.

## `flash_bevpool_sca/` — original (FlashSCA operator)
Author's own TensorRT plugin for FlashSCA, same minimal 4-file structure as
above. Built by `scripts/build_flashsca_trtplugin.sh`. Provides the FlashSCA
TensorRT deployment path.