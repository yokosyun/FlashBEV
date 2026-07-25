// Copyright 2026 Shunsuke Yokokawa
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

namespace flashbev::tensorrt::plugins::flash_bevpool_sca {

// Forward-only inference kernel for the BEVFormer-faithful FlashBEV variant
// (`flash_bevpool_sca` in the PyTorch package). Math matches that variant:
//   - Z attention pool (weights have a Z dim, softmaxed over L*P*Z by caller).
//   - Per-query camera-count averaging.
//   - Half-pixel shift + zero-pad bilinear (grid_sample(align_corners=False)).
//
// Inputs (device pointers):
//   value:               [B, N, total_HW, C]
//   projection_matrices: [B, N, 3, 4] (12 floats per cam, row-major rows 0..2)
//   sampling_offsets:    [B, Y, X, H, L, P, Z, 2] (feature-pixel coords per level)
//   attention_weights:   [B, Y, X, H, L, P, Z] (softmaxed by caller)
//   spatial_shapes_dev:  [L, 2] int (h_l, w_l per level)
//   level_start_index_dev: [L] int (HW offset into total_HW)
//
// Static scalars:
//   image_h, image_w, num_heads, num_levels, num_points_per_anchor (P), grid_x/y/z,
//   voxel_size_x/y/z, voxel_x/y/z_min, epsilon
//
// Output (device pointer):
//   out: [B, Y, X, C]

cudaError_t flashBEVPoolSCAForward(
    const void *value, const void *projection_matrices,
    const void *sampling_offsets, const void *attention_weights,
    const int *spatial_shapes_dev, const int *level_start_index_dev,
    int batch_size, int num_cameras, int total_hw, int num_channels,
    int num_levels, int num_heads, int num_points,
    int grid_x, int grid_y, int grid_z,
    int image_h, int image_w,
    float voxel_size_x, float voxel_size_y, float voxel_size_z,
    float voxel_x_min, float voxel_y_min, float voxel_z_min,
    float epsilon, bool use_fp16,
    void *output, cudaStream_t stream);

} // namespace flashbev::tensorrt::plugins::flash_bevpool_sca
