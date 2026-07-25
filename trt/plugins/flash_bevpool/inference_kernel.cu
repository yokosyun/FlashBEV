// Copyright 2026 Shunsuke Yokokawa
// SPDX-License-Identifier: Apache-2.0

#include "inference_kernel.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace flashbev::tensorrt::plugins::flash_bevpool {

namespace {

template <typename T> __device__ inline float toFloat(T value);

template <> __device__ inline float toFloat<float>(float value) {
  return value;
}

template <> __device__ inline float toFloat<half>(half value) {
  return __half2float(value);
}

template <typename T> __device__ inline T fromFloat(float value);

template <> __device__ inline float fromFloat<float>(float value) {
  return value;
}

template <> __device__ inline half fromFloat<half>(float value) {
  return __float2half_rn(value);
}

template <typename T>
__global__ void flashBEVPoolKernel(
    int num_channels, int num_cameras, int batch_size, int depth_distribution,
    float epsilon, const T *__restrict__ depth_params,
    const T *__restrict__ image_feats,
    const T *__restrict__ projection_matrices,
    const int *__restrict__ feature_size, const int *__restrict__ image_size,
    int grid_x, int grid_y, int grid_z, float voxel_size_x, float voxel_size_y,
    float voxel_size_z, float voxel_x_min, float voxel_y_min, float voxel_z_min,
    T *__restrict__ output) {
  const int thread_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (thread_index >= batch_size * grid_x * grid_y * num_channels) {
    return;
  }

  const int channel_index = thread_index % num_channels;
  const int batched_bev_index = thread_index / num_channels;
  const int batch_idx = batched_bev_index / (grid_x * grid_y);
  const int bev_index = batched_bev_index % (grid_x * grid_y);
  const int x_idx = bev_index % grid_x;
  const int y_idx = bev_index / grid_x;

  const float voxel_x =
      voxel_x_min + (static_cast<float>(x_idx) + 0.5F) * voxel_size_x;
  const float voxel_y =
      voxel_y_min + (static_cast<float>(y_idx) + 0.5F) * voxel_size_y;
  const int image_height = __ldg(&image_size[0]);
  const int image_width = __ldg(&image_size[1]);
  float out_val = 0.0F;
  constexpr int kNumProjParams = 12;
  const int batch_proj_base = batch_idx * num_cameras * kNumProjParams;

  for (int z_idx = 0; z_idx < grid_z; ++z_idx) {
    const float voxel_z =
        voxel_z_min + (static_cast<float>(z_idx) + 0.5F) * voxel_size_z;
    float accumulator = 0.0F;
    float camera_valid_count = 0.0F;

    for (int cam_idx = 0; cam_idx < num_cameras; ++cam_idx) {
      const T *__restrict__ proj_ptr =
          projection_matrices + batch_proj_base + cam_idx * kNumProjParams;

      const float img_d = toFloat(__ldg(&proj_ptr[8])) * voxel_x +
                          toFloat(__ldg(&proj_ptr[9])) * voxel_y +
                          toFloat(__ldg(&proj_ptr[10])) * voxel_z +
                          toFloat(__ldg(&proj_ptr[11]));
      if (img_d <= 0.0F) {
        continue;
      }

      float img_u = toFloat(__ldg(&proj_ptr[0])) * voxel_x +
                    toFloat(__ldg(&proj_ptr[1])) * voxel_y +
                    toFloat(__ldg(&proj_ptr[2])) * voxel_z +
                    toFloat(__ldg(&proj_ptr[3]));
      float img_v = toFloat(__ldg(&proj_ptr[4])) * voxel_x +
                    toFloat(__ldg(&proj_ptr[5])) * voxel_y +
                    toFloat(__ldg(&proj_ptr[6])) * voxel_z +
                    toFloat(__ldg(&proj_ptr[7]));
      const float clamped_d = fmaxf(img_d, epsilon);
      img_u /= clamped_d;
      img_v /= clamped_d;

      const int feat_h =
          __ldg(&feature_size[batch_idx * num_cameras * 2 + cam_idx * 2]);
      const int feat_w =
          __ldg(&feature_size[batch_idx * num_cameras * 2 + cam_idx * 2 + 1]);
      const float feat_u =
          img_u / static_cast<float>(image_width) * static_cast<float>(feat_w);
      const float feat_v =
          img_v / static_cast<float>(image_height) * static_cast<float>(feat_h);
      if (feat_u < 0.0F || feat_u >= static_cast<float>(feat_w) ||
          feat_v < 0.0F || feat_v >= static_cast<float>(feat_h)) {
        continue;
      }

      const int batch_cam_idx = batch_idx * num_cameras + cam_idx;
      const int feat_hw = feat_h * feat_w;
      int u0 = static_cast<int>(floorf(feat_u));
      int v0 = static_cast<int>(floorf(feat_v));
      const float du = feat_u - static_cast<float>(u0);
      const float dv = feat_v - static_cast<float>(v0);
      u0 = max(0, min(u0, feat_w - 1));
      const int u1 = max(0, min(u0 + 1, feat_w - 1));
      v0 = max(0, min(v0, feat_h - 1));
      const int v1 = max(0, min(v0 + 1, feat_h - 1));

      const float w00 = (1.0F - du) * (1.0F - dv);
      const float w01 = (1.0F - du) * dv;
      const float w10 = du * (1.0F - dv);
      const float w11 = du * dv;

      const int idx00 = batch_cam_idx * feat_hw * num_channels +
                        v0 * feat_w * num_channels + u0 * num_channels;
      const int idx01 = batch_cam_idx * feat_hw * num_channels +
                        v1 * feat_w * num_channels + u0 * num_channels;
      const int idx10 = batch_cam_idx * feat_hw * num_channels +
                        v0 * feat_w * num_channels + u1 * num_channels;
      const int idx11 = batch_cam_idx * feat_hw * num_channels +
                        v1 * feat_w * num_channels + u1 * num_channels;

      accumulator += w00 * toFloat(image_feats[idx00 + channel_index]) +
                     w01 * toFloat(image_feats[idx01 + channel_index]) +
                     w10 * toFloat(image_feats[idx10 + channel_index]) +
                     w11 * toFloat(image_feats[idx11 + channel_index]);
      camera_valid_count += 1.0F;
    }

    if (camera_valid_count > 0.0F) {
      out_val += accumulator / camera_valid_count;
    }
  }

  const int out_base = batch_idx * grid_x * grid_y * num_channels +
                       y_idx * grid_x * num_channels + x_idx * num_channels;
  output[out_base + channel_index] = fromFloat<T>(out_val);
}

} // namespace

cudaError_t
flashBEVPoolForward(const void *image_feats, const void *projection_matrices,
                    const int *feature_size, const int *image_size,
                    const void *depth_params, int batch_size, int num_cameras,
                    int feat_height, int feat_width, int num_channels,
                    int grid_x, int grid_y, int grid_z, const float *roi_range,
                    float epsilon, int depth_distribution, bool use_fp16,
                    void *output, cudaStream_t stream) {
  if (num_channels <= 0 || (num_channels % 4) != 0 || feat_height <= 0 ||
      feat_width <= 0 || grid_x <= 0 || grid_y <= 0 || grid_z <= 0) {
    return cudaErrorInvalidValue;
  }

  const float voxel_size_x =
      (roi_range[1] - roi_range[0]) / static_cast<float>(grid_x);
  const float voxel_size_y =
      (roi_range[3] - roi_range[2]) / static_cast<float>(grid_y);
  const float voxel_size_z =
      (roi_range[5] - roi_range[4]) / static_cast<float>(grid_z);

  const int total_threads = batch_size * grid_x * grid_y * num_channels;
  constexpr int kBlockSize = 256;
  const int grid_size = (total_threads + kBlockSize - 1) / kBlockSize;

  if (use_fp16) {
    flashBEVPoolKernel<half><<<grid_size, kBlockSize, 0, stream>>>(
        num_channels, num_cameras, batch_size, depth_distribution, epsilon,
        static_cast<const half *>(depth_params),
        static_cast<const half *>(image_feats),
        static_cast<const half *>(projection_matrices), feature_size,
        image_size, grid_x, grid_y, grid_z, voxel_size_x, voxel_size_y,
        voxel_size_z, roi_range[0], roi_range[2], roi_range[4],
        static_cast<half *>(output));
  } else {
    flashBEVPoolKernel<float><<<grid_size, kBlockSize, 0, stream>>>(
        num_channels, num_cameras, batch_size, depth_distribution, epsilon,
        static_cast<const float *>(depth_params),
        static_cast<const float *>(image_feats),
        static_cast<const float *>(projection_matrices), feature_size,
        image_size, grid_x, grid_y, grid_z, voxel_size_x, voxel_size_y,
        voxel_size_z, roi_range[0], roi_range[2], roi_range[4],
        static_cast<float *>(output));
  }
  return cudaGetLastError();
}

} // namespace flashbev::tensorrt::plugins::flash_bevpool
