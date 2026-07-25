// Copyright 2026 Shunsuke Yokokawa
// SPDX-License-Identifier: Apache-2.0

#include "inference_kernel.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace flashbev::tensorrt::plugins::flash_bevpool_sca {

namespace {

template <typename T> __device__ inline float toFloat(T value);
template <> __device__ inline float toFloat<float>(float value) { return value; }
template <> __device__ inline float toFloat<half>(half value) { return __half2float(value); }

template <typename T> __device__ inline T fromFloat(float value);
template <> __device__ inline float fromFloat<float>(float value) { return value; }
template <> __device__ inline half fromFloat<half>(float value) { return __float2half_rn(value); }

template <typename T>
__global__ void flashBEVPoolSCAKernel(
    int num_channels, int num_cameras, int batch_size,
    int num_levels, int num_heads, int num_points,
    float epsilon,
    const T *__restrict__ value,
    const T *__restrict__ projection_matrices,
    const T *__restrict__ sampling_offsets,
    const T *__restrict__ attention_weights,
    const int *__restrict__ spatial_shapes,
    const int *__restrict__ level_start_index,
    int image_h, int image_w,
    int grid_x, int grid_y, int grid_z,
    float voxel_size_x, float voxel_size_y, float voxel_size_z,
    float voxel_x_min, float voxel_y_min, float voxel_z_min,
    int value_stride_n,
    T *__restrict__ output) {
  const int thread_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (thread_index >= batch_size * grid_x * grid_y * num_channels) return;

  const int channel_index = thread_index % num_channels;
  const int batched_bev_index = thread_index / num_channels;
  const int batch_idx = batched_bev_index / (grid_x * grid_y);
  const int bev_index = batched_bev_index % (grid_x * grid_y);
  const int x_idx = bev_index % grid_x;
  const int y_idx = bev_index / grid_x;

  const int channels_per_head = num_channels / num_heads;
  const int head_idx = channel_index / channels_per_head;

  const float voxel_x = voxel_x_min + (static_cast<float>(x_idx) + 0.5F) * voxel_size_x;
  const float voxel_y = voxel_y_min + (static_cast<float>(y_idx) + 0.5F) * voxel_size_y;
  const float img_h_f = static_cast<float>(image_h);
  const float img_w_f = static_cast<float>(image_w);
  constexpr int kNumProjParams = 12;
  const int batch_proj_base = batch_idx * num_cameras * kNumProjParams;

  const int off_HLPZ2 = num_heads * num_levels * num_points * grid_z * 2;
  const int off_LPZ2  = num_levels * num_points * grid_z * 2;
  const int off_PZ2   = num_points * grid_z * 2;
  const int off_Z2    = grid_z * 2;
  const int wgt_HLPZ  = num_heads * num_levels * num_points * grid_z;
  const int wgt_LPZ   = num_levels * num_points * grid_z;
  const int wgt_PZ    = num_points * grid_z;
  const int off_base_bxyh =
      batch_idx * (grid_y * grid_x * off_HLPZ2)
    + y_idx    * (grid_x * off_HLPZ2)
    + x_idx    * off_HLPZ2
    + head_idx * off_LPZ2;
  const int wgt_base_bxyh =
      batch_idx * (grid_y * grid_x * wgt_HLPZ)
    + y_idx    * (grid_x * wgt_HLPZ)
    + x_idx    * wgt_HLPZ
    + head_idx * wgt_LPZ;

  // Pass 1: count valid cams per query (cam sees this BEV cell at any pillar).
  int valid_cam_per_query = 0;
  for (int cam_idx = 0; cam_idx < num_cameras; ++cam_idx) {
    const T *__restrict__ pp = projection_matrices + batch_proj_base + cam_idx * kNumProjParams;
    bool any_pillar_valid = false;
    for (int z_idx = 0; z_idx < grid_z; ++z_idx) {
      const float voxel_z = voxel_z_min + (static_cast<float>(z_idx) + 0.5F) * voxel_size_z;
      const float img_d = toFloat(__ldg(&pp[8])) * voxel_x +
                          toFloat(__ldg(&pp[9])) * voxel_y +
                          toFloat(__ldg(&pp[10])) * voxel_z +
                          toFloat(__ldg(&pp[11]));
      if (img_d <= 0.0F) continue;
      float img_u = toFloat(__ldg(&pp[0])) * voxel_x +
                    toFloat(__ldg(&pp[1])) * voxel_y +
                    toFloat(__ldg(&pp[2])) * voxel_z +
                    toFloat(__ldg(&pp[3]));
      float img_v = toFloat(__ldg(&pp[4])) * voxel_x +
                    toFloat(__ldg(&pp[5])) * voxel_y +
                    toFloat(__ldg(&pp[6])) * voxel_z +
                    toFloat(__ldg(&pp[7]));
      const float clamped_d = fmaxf(img_d, epsilon);
      img_u /= clamped_d; img_v /= clamped_d;
      if (img_u >= 0.0F && img_u < img_w_f && img_v >= 0.0F && img_v < img_h_f) {
        any_pillar_valid = true;
        break;
      }
    }
    if (any_pillar_valid) ++valid_cam_per_query;
  }
  const float inv_count = (valid_cam_per_query > 0)
                              ? 1.0F / static_cast<float>(valid_cam_per_query)
                              : 0.0F;

  // Pass 2: accumulate weighted samples (half-pixel shift + zero-pad bilinear).
  float out_val = 0.0F;
  for (int cam_idx = 0; cam_idx < num_cameras; ++cam_idx) {
    const T *__restrict__ pp = projection_matrices + batch_proj_base + cam_idx * kNumProjParams;
    const int batch_cam_idx = batch_idx * num_cameras + cam_idx;
    for (int z_idx = 0; z_idx < grid_z; ++z_idx) {
      const float voxel_z = voxel_z_min + (static_cast<float>(z_idx) + 0.5F) * voxel_size_z;
      const float img_d = toFloat(__ldg(&pp[8])) * voxel_x +
                          toFloat(__ldg(&pp[9])) * voxel_y +
                          toFloat(__ldg(&pp[10])) * voxel_z +
                          toFloat(__ldg(&pp[11]));
      if (img_d <= 0.0F) continue;
      float img_u = toFloat(__ldg(&pp[0])) * voxel_x +
                    toFloat(__ldg(&pp[1])) * voxel_y +
                    toFloat(__ldg(&pp[2])) * voxel_z +
                    toFloat(__ldg(&pp[3]));
      float img_v = toFloat(__ldg(&pp[4])) * voxel_x +
                    toFloat(__ldg(&pp[5])) * voxel_y +
                    toFloat(__ldg(&pp[6])) * voxel_z +
                    toFloat(__ldg(&pp[7]));
      const float clamped_d = fmaxf(img_d, epsilon);
      img_u /= clamped_d; img_v /= clamped_d;
      if (img_u < 0.0F || img_u >= img_w_f || img_v < 0.0F || img_v >= img_h_f) continue;

      for (int l = 0; l < num_levels; ++l) {
        const int h_l = __ldg(&spatial_shapes[l * 2 + 0]);
        const int w_l = __ldg(&spatial_shapes[l * 2 + 1]);
        const int start_l = __ldg(&level_start_index[l]);
        const float base_u = img_u / img_w_f * static_cast<float>(w_l) - 0.5F;
        const float base_v = img_v / img_h_f * static_cast<float>(h_l) - 0.5F;
        const int level_value_base = batch_cam_idx * value_stride_n * num_channels
                                   + start_l * num_channels;

        for (int p = 0; p < num_points; ++p) {
          const int off_idx = off_base_bxyh + l * off_PZ2 + p * off_Z2 + z_idx * 2;
          const float du = toFloat(__ldg(&sampling_offsets[off_idx + 0]));
          const float dv = toFloat(__ldg(&sampling_offsets[off_idx + 1]));
          const float feat_u = base_u + du;
          const float feat_v = base_v + dv;

          const int u0 = static_cast<int>(floorf(feat_u));
          const int v0 = static_cast<int>(floorf(feat_v));
          const float du_f = feat_u - static_cast<float>(u0);
          const float dv_f = feat_v - static_cast<float>(v0);
          const int u1 = u0 + 1;
          const int v1 = v0 + 1;
          const float w00 = (1.0F - du_f) * (1.0F - dv_f);
          const float w01 = (1.0F - du_f) * dv_f;
          const float w10 = du_f * (1.0F - dv_f);
          const float w11 = du_f * dv_f;

          const bool u0v0 = (u0 >= 0 && u0 < w_l && v0 >= 0 && v0 < h_l);
          const bool u0v1 = (u0 >= 0 && u0 < w_l && v1 >= 0 && v1 < h_l);
          const bool u1v0 = (u1 >= 0 && u1 < w_l && v0 >= 0 && v0 < h_l);
          const bool u1v1 = (u1 >= 0 && u1 < w_l && v1 >= 0 && v1 < h_l);
          const float f00 = u0v0
              ? toFloat(value[level_value_base + (v0 * w_l + u0) * num_channels + channel_index]) : 0.0F;
          const float f01 = u0v1
              ? toFloat(value[level_value_base + (v1 * w_l + u0) * num_channels + channel_index]) : 0.0F;
          const float f10 = u1v0
              ? toFloat(value[level_value_base + (v0 * w_l + u1) * num_channels + channel_index]) : 0.0F;
          const float f11 = u1v1
              ? toFloat(value[level_value_base + (v1 * w_l + u1) * num_channels + channel_index]) : 0.0F;
          const float fv = w00 * f00 + w01 * f01 + w10 * f10 + w11 * f11;

          const int wgt_idx = wgt_base_bxyh + l * wgt_PZ + p * grid_z + z_idx;
          const float w_attn = toFloat(__ldg(&attention_weights[wgt_idx]));
          out_val += w_attn * fv;
        }
      }
    }
  }

  out_val *= inv_count;
  const int out_base = batch_idx * grid_x * grid_y * num_channels +
                       y_idx * grid_x * num_channels + x_idx * num_channels;
  output[out_base + channel_index] = fromFloat<T>(out_val);
}

} // namespace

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
    void *output, cudaStream_t stream) {
  if (num_channels <= 0 || num_heads <= 0 || (num_channels % num_heads) != 0 ||
      grid_x <= 0 || grid_y <= 0 || grid_z <= 0 || num_levels <= 0 || num_points <= 0) {
    return cudaErrorInvalidValue;
  }

  const int total_threads = batch_size * grid_x * grid_y * num_channels;
  constexpr int kBlockSize = 256;
  const int grid_size = (total_threads + kBlockSize - 1) / kBlockSize;

  if (use_fp16) {
    flashBEVPoolSCAKernel<half><<<grid_size, kBlockSize, 0, stream>>>(
        num_channels, num_cameras, batch_size,
        num_levels, num_heads, num_points, epsilon,
        static_cast<const half *>(value),
        static_cast<const half *>(projection_matrices),
        static_cast<const half *>(sampling_offsets),
        static_cast<const half *>(attention_weights),
        spatial_shapes_dev, level_start_index_dev,
        image_h, image_w,
        grid_x, grid_y, grid_z,
        voxel_size_x, voxel_size_y, voxel_size_z,
        voxel_x_min, voxel_y_min, voxel_z_min,
        total_hw,
        static_cast<half *>(output));
  } else {
    flashBEVPoolSCAKernel<float><<<grid_size, kBlockSize, 0, stream>>>(
        num_channels, num_cameras, batch_size,
        num_levels, num_heads, num_points, epsilon,
        static_cast<const float *>(value),
        static_cast<const float *>(projection_matrices),
        static_cast<const float *>(sampling_offsets),
        static_cast<const float *>(attention_weights),
        spatial_shapes_dev, level_start_index_dev,
        image_h, image_w,
        grid_x, grid_y, grid_z,
        voxel_size_x, voxel_size_y, voxel_size_z,
        voxel_x_min, voxel_y_min, voxel_z_min,
        total_hw,
        static_cast<float *>(output));
  }
  return cudaGetLastError();
}

} // namespace flashbev::tensorrt::plugins::flash_bevpool_sca
