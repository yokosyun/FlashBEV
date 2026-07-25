// Copyright 2026 Shunsuke Yokokawa
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>

namespace flashbev::tensorrt::plugins::flash_bevpool {

cudaError_t
flashBEVPoolForward(const void *image_feats, const void *projection_matrices,
                    const int *feature_size, const int *image_size,
                    const void *depth_params, int batch_size, int num_cameras,
                    int feat_height, int feat_width, int num_channels,
                    int grid_x, int grid_y, int grid_z, const float *roi_range,
                    float epsilon, int depth_distribution, bool use_fp16,
                    void *output, cudaStream_t stream);

} // namespace flashbev::tensorrt::plugins::flash_bevpool
