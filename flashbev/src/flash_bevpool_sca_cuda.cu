// BEVFormer-faithful fused kernel.
//
// BEVFormer-faithful design (vs a generic multi-level/head/point deformable
// BEV pooling):
//   1. Z-attention pool: attention_weights gain a Z dimension, so the softmax
//      pool is over (L * P * Z) — every (z_anchor, level, point) sample has its
//      own learned weight.
//   2. Per-query camera-count averaging: count is the number of cameras that
//      see the BEV cell in *any* pillar; one divide at the end (matches
//      BEVFormer SCA's `slots / count`).
//   3. Half-pixel shift + zero-padded bilinear: matches
//      `grid_sample(align_corners=False, padding_mode='zeros')` exactly.
//
// Inputs:
//   value             [B, N, total_HW, C]
//   spatial_shapes    [L, 2]
//   level_start_index [L]
//   projection_matrices [B, N, 3, 4]
//   image_size        [2]
//   sampling_offsets  [B, Y, X, H, L, P, Z, 2]   <-- per-z offset
//   attention_weights [B, Y, X, H, L, P, Z]      <-- per-z weight (softmaxed
//                                                    over L*P*Z in caller)
// Output: [B, Y, X, C]

#include <stdio.h>

__global__ void flash_bevpool_sca_kernel(
    int num_channels, int num_cameras, int batch_size,
    int num_levels, int num_heads, int num_points,
    float epsilon,
    const float *__restrict__ value,
    const float *__restrict__ projection_matrices,
    const int   *__restrict__ spatial_shapes,
    const int   *__restrict__ level_start_index,
    const int   *__restrict__ image_size,
    const float *__restrict__ sampling_offsets,
    const float *__restrict__ attention_weights,
    int grid_x, int grid_y, int grid_z,
    float voxel_size_x, float voxel_size_y, float voxel_size_z,
    float voxel_x_min, float voxel_y_min, float voxel_z_min,
    int   value_stride_n,
    float* __restrict__ out
) {
  int thread_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (thread_index >= batch_size * grid_x * grid_y * num_channels) return;
  int channel_index = thread_index % num_channels;
  int batched_bev_index = thread_index / num_channels;
  int batch_idx = batched_bev_index / (grid_x * grid_y);
  int bev_index = batched_bev_index % (grid_x * grid_y);
  int x_idx = bev_index % grid_x;
  int y_idx = bev_index / grid_x;

  int channels_per_head = num_channels / num_heads;
  int head_idx = channel_index / channels_per_head;

  float voxel_x = voxel_x_min + (x_idx + 0.5f) * voxel_size_x;
  float voxel_y = voxel_y_min + (y_idx + 0.5f) * voxel_size_y;
  float img_h = (float)image_size[0];
  float img_w = (float)image_size[1];
  const int num_proj_params = 12;
  const int batch_proj_base = batch_idx * num_cameras * num_proj_params;

  // Strides for sampling_offsets [B,Y,X,H,L,P,Z,2] and attention_weights [B,Y,X,H,L,P,Z].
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
  for (int cam_idx = 0; cam_idx < num_cameras; cam_idx++) {
    const float* pp = projection_matrices + batch_proj_base + cam_idx * num_proj_params;
    bool any_pillar_valid = false;
    for (int z_idx = 0; z_idx < grid_z; z_idx++) {
      float voxel_z = voxel_z_min + (z_idx + 0.5f) * voxel_size_z;
      float img_d = pp[8]*voxel_x + pp[9]*voxel_y + pp[10]*voxel_z + pp[11];
      if (img_d <= 0.0f) continue;
      float img_u = pp[0]*voxel_x + pp[1]*voxel_y + pp[2]*voxel_z + pp[3];
      float img_v = pp[4]*voxel_x + pp[5]*voxel_y + pp[6]*voxel_z + pp[7];
      float clamped_d = fmaxf(img_d, epsilon);
      img_u /= clamped_d; img_v /= clamped_d;
      if (img_u >= 0.0f && img_u < img_w && img_v >= 0.0f && img_v < img_h) {
        any_pillar_valid = true;
        break;
      }
    }
    if (any_pillar_valid) valid_cam_per_query++;
  }
  float inv_count = (valid_cam_per_query > 0) ? 1.0f / (float)valid_cam_per_query : 0.0f;

  // Pass 2: accumulate weighted samples.
  float out_val = 0.0f;
  for (int cam_idx = 0; cam_idx < num_cameras; cam_idx++) {
    const float* pp = projection_matrices + batch_proj_base + cam_idx * num_proj_params;
    int batch_cam_idx = batch_idx * num_cameras + cam_idx;
    for (int z_idx = 0; z_idx < grid_z; z_idx++) {
      float voxel_z = voxel_z_min + (z_idx + 0.5f) * voxel_size_z;
      float img_d = pp[8]*voxel_x + pp[9]*voxel_y + pp[10]*voxel_z + pp[11];
      if (img_d <= 0.0f) continue;
      float img_u = pp[0]*voxel_x + pp[1]*voxel_y + pp[2]*voxel_z + pp[3];
      float img_v = pp[4]*voxel_x + pp[5]*voxel_y + pp[6]*voxel_z + pp[7];
      float clamped_d = fmaxf(img_d, epsilon);
      img_u /= clamped_d; img_v /= clamped_d;
      if (img_u < 0.0f || img_u >= img_w || img_v < 0.0f || img_v >= img_h) continue;

      for (int l = 0; l < num_levels; l++) {
        int h_l = spatial_shapes[l*2 + 0];
        int w_l = spatial_shapes[l*2 + 1];
        int start_l = level_start_index[l];
        // Half-pixel shift to match grid_sample(align_corners=False).
        float base_u = img_u / img_w * (float)w_l - 0.5f;
        float base_v = img_v / img_h * (float)h_l - 0.5f;
        int level_value_base = batch_cam_idx * value_stride_n * num_channels
                             + start_l * num_channels;

        for (int p = 0; p < num_points; p++) {
          int off_idx = off_base_bxyh + l * off_PZ2 + p * off_Z2 + z_idx * 2;
          float du = sampling_offsets[off_idx + 0];
          float dv = sampling_offsets[off_idx + 1];
          float feat_u = base_u + du;
          float feat_v = base_v + dv;

          int u0 = floorf(feat_u);
          int v0 = floorf(feat_v);
          float du_f = feat_u - u0;
          float dv_f = feat_v - v0;
          int u1 = u0 + 1;
          int v1 = v0 + 1;
          float w00 = (1-du_f)*(1-dv_f), w01 = (1-du_f)*dv_f,
                w10 = du_f*(1-dv_f),     w11 = du_f*dv_f;

          // Zero-pad: out-of-bounds corners contribute 0 (no read).
          float f00 = (u0 >= 0 && u0 < w_l && v0 >= 0 && v0 < h_l)
                      ? value[level_value_base + (v0 * w_l + u0) * num_channels + channel_index] : 0.0f;
          float f01 = (u0 >= 0 && u0 < w_l && v1 >= 0 && v1 < h_l)
                      ? value[level_value_base + (v1 * w_l + u0) * num_channels + channel_index] : 0.0f;
          float f10 = (u1 >= 0 && u1 < w_l && v0 >= 0 && v0 < h_l)
                      ? value[level_value_base + (v0 * w_l + u1) * num_channels + channel_index] : 0.0f;
          float f11 = (u1 >= 0 && u1 < w_l && v1 >= 0 && v1 < h_l)
                      ? value[level_value_base + (v1 * w_l + u1) * num_channels + channel_index] : 0.0f;
          float fv = w00*f00 + w01*f01 + w10*f10 + w11*f11;

          int wgt_idx = wgt_base_bxyh + l * wgt_PZ + p * grid_z + z_idx;
          float w_attn = attention_weights[wgt_idx];
          out_val += w_attn * fv;
        }
      }
    }
  }

  out_val *= inv_count;
  int out_base = (grid_x*grid_y*num_channels)*batch_idx
               + (grid_x*num_channels)*y_idx
               + num_channels*x_idx;
  out[out_base + channel_index] = out_val;
}


__global__ void flash_bevpool_sca_grad_kernel(
    int num_channels, int num_cameras, int batch_size,
    int num_levels, int num_heads, int num_points,
    float epsilon,
    const float* out_grad,
    const float* value,
    const float* projection_matrices,
    const int*   spatial_shapes,
    const int*   level_start_index,
    const int*   image_size,
    const float* roi_range,
    const float* sampling_offsets,
    const float* attention_weights,
    int grid_x, int grid_y, int grid_z,
    int   value_stride_n,
    float* value_grad,
    float* sampling_offsets_grad,
    float* attention_weights_grad
) {
  int thread_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (thread_index >= batch_size * grid_x * grid_y * num_channels) return;
  int channel_index = thread_index % num_channels;
  int batched_bev_index = thread_index / num_channels;
  int batch_idx = batched_bev_index / (grid_x * grid_y);
  int bev_index = batched_bev_index % (grid_x * grid_y);
  int x_idx = bev_index % grid_x;
  int y_idx = bev_index / grid_x;

  int channels_per_head = num_channels / num_heads;
  int head_idx = channel_index / channels_per_head;

  int out_offset = batch_idx*grid_x*grid_y*num_channels
                 + y_idx*grid_x*num_channels
                 + x_idx*num_channels + channel_index;
  float grad_out = out_grad[out_offset];

  float voxel_size_x = (roi_range[1] - roi_range[0]) / grid_x;
  float voxel_size_y = (roi_range[3] - roi_range[2]) / grid_y;
  float voxel_size_z = (roi_range[5] - roi_range[4]) / grid_z;
  float voxel_x = roi_range[0] + (x_idx + 0.5f) * voxel_size_x;
  float voxel_y = roi_range[2] + (y_idx + 0.5f) * voxel_size_y;
  float img_h = (float)image_size[0];
  float img_w = (float)image_size[1];
  const int num_proj_params = 12;
  const int batch_proj_base = batch_idx * num_cameras * num_proj_params;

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

  // Pass 1: valid_cam_per_query.
  int valid_cam_per_query = 0;
  for (int cam_idx = 0; cam_idx < num_cameras; cam_idx++) {
    const float* pp = projection_matrices + batch_proj_base + cam_idx * num_proj_params;
    bool any_pillar_valid = false;
    for (int z_idx = 0; z_idx < grid_z; z_idx++) {
      float voxel_z = roi_range[4] + (z_idx + 0.5f) * voxel_size_z;
      float img_d = pp[8]*voxel_x + pp[9]*voxel_y + pp[10]*voxel_z + pp[11];
      if (img_d <= 0.0f) continue;
      float img_u = pp[0]*voxel_x + pp[1]*voxel_y + pp[2]*voxel_z + pp[3];
      float img_v = pp[4]*voxel_x + pp[5]*voxel_y + pp[6]*voxel_z + pp[7];
      float clamped_d = fmaxf(img_d, epsilon);
      img_u /= clamped_d; img_v /= clamped_d;
      if (img_u >= 0.0f && img_u < img_w && img_v >= 0.0f && img_v < img_h) {
        any_pillar_valid = true; break;
      }
    }
    if (any_pillar_valid) valid_cam_per_query++;
  }
  float inv_count = (valid_cam_per_query > 0) ? 1.0f / (float)valid_cam_per_query : 0.0f;

  // Pass 2: scatter grads.
  for (int cam_idx = 0; cam_idx < num_cameras; cam_idx++) {
    const float* pp = projection_matrices + batch_proj_base + cam_idx * num_proj_params;
    int batch_cam_idx = batch_idx * num_cameras + cam_idx;
    for (int z_idx = 0; z_idx < grid_z; z_idx++) {
      float voxel_z = roi_range[4] + (z_idx + 0.5f) * voxel_size_z;
      float img_d = pp[8]*voxel_x + pp[9]*voxel_y + pp[10]*voxel_z + pp[11];
      if (img_d <= 0.0f) continue;
      float img_u = pp[0]*voxel_x + pp[1]*voxel_y + pp[2]*voxel_z + pp[3];
      float img_v = pp[4]*voxel_x + pp[5]*voxel_y + pp[6]*voxel_z + pp[7];
      float clamped_d = fmaxf(img_d, epsilon);
      img_u /= clamped_d; img_v /= clamped_d;
      if (img_u < 0.0f || img_u >= img_w || img_v < 0.0f || img_v >= img_h) continue;

      for (int l = 0; l < num_levels; l++) {
        int h_l = spatial_shapes[l*2 + 0];
        int w_l = spatial_shapes[l*2 + 1];
        int start_l = level_start_index[l];
        float base_u = img_u / img_w * (float)w_l - 0.5f;
        float base_v = img_v / img_h * (float)h_l - 0.5f;
        int level_value_base = batch_cam_idx * value_stride_n * num_channels
                             + start_l * num_channels;

        for (int p = 0; p < num_points; p++) {
          int off_idx = off_base_bxyh + l * off_PZ2 + p * off_Z2 + z_idx * 2;
          float du = sampling_offsets[off_idx + 0];
          float dv = sampling_offsets[off_idx + 1];
          float feat_u = base_u + du;
          float feat_v = base_v + dv;

          int u0 = floorf(feat_u);
          int v0 = floorf(feat_v);
          float du_f = feat_u - u0;
          float dv_f = feat_v - v0;
          int u1 = u0 + 1;
          int v1 = v0 + 1;
          float w00 = (1-du_f)*(1-dv_f), w01 = (1-du_f)*dv_f,
                w10 = du_f*(1-dv_f),     w11 = du_f*dv_f;

          bool u0v0 = (u0 >= 0 && u0 < w_l && v0 >= 0 && v0 < h_l);
          bool u0v1 = (u0 >= 0 && u0 < w_l && v1 >= 0 && v1 < h_l);
          bool u1v0 = (u1 >= 0 && u1 < w_l && v0 >= 0 && v0 < h_l);
          bool u1v1 = (u1 >= 0 && u1 < w_l && v1 >= 0 && v1 < h_l);
          int idx00 = level_value_base + (v0 * w_l + u0) * num_channels + channel_index;
          int idx01 = level_value_base + (v1 * w_l + u0) * num_channels + channel_index;
          int idx10 = level_value_base + (v0 * w_l + u1) * num_channels + channel_index;
          int idx11 = level_value_base + (v1 * w_l + u1) * num_channels + channel_index;
          float f00 = u0v0 ? value[idx00] : 0.0f;
          float f01 = u0v1 ? value[idx01] : 0.0f;
          float f10 = u1v0 ? value[idx10] : 0.0f;
          float f11 = u1v1 ? value[idx11] : 0.0f;
          float fv = w00*f00 + w01*f01 + w10*f10 + w11*f11;

          int wgt_idx = wgt_base_bxyh + l * wgt_PZ + p * grid_z + z_idx;
          float w_attn = attention_weights[wgt_idx];
          float coeff_v = grad_out * inv_count * w_attn;

          // dL/d(value): scatter only to in-bounds corners.
          if (u0v0) atomicAdd(&value_grad[idx00], coeff_v * w00);
          if (u0v1) atomicAdd(&value_grad[idx01], coeff_v * w01);
          if (u1v0) atomicAdd(&value_grad[idx10], coeff_v * w10);
          if (u1v1) atomicAdd(&value_grad[idx11], coeff_v * w11);

          // dL/d(feat_u, feat_v) — bilinear-position gradient with zero-pad
          // f00..f11 already 0 if out of bounds, so the standard formula works.
          float ds_du = (1.0f - dv_f) * (f10 - f00) + dv_f * (f11 - f01);
          float ds_dv = (1.0f - du_f) * (f01 - f00) + du_f * (f11 - f10);
          atomicAdd(&sampling_offsets_grad[off_idx + 0], coeff_v * ds_du);
          atomicAdd(&sampling_offsets_grad[off_idx + 1], coeff_v * ds_dv);

          atomicAdd(&attention_weights_grad[wgt_idx], grad_out * inv_count * fv);
        }
      }
    }
  }
}


void flash_bevpool_sca(
    int total_threads,
    int num_channels, int num_cameras, int batch_size,
    int num_levels, int num_heads, int num_points,
    float epsilon,
    const float* value, const float* projection_matrices,
    const int* spatial_shapes, const int* level_start_index, const int* image_size,
    const float* sampling_offsets, const float* attention_weights,
    int grid_x, int grid_y, int grid_z,
    float voxel_size_x, float voxel_size_y, float voxel_size_z,
    float voxel_x_min, float voxel_y_min, float voxel_z_min,
    int value_stride_n,
    float* out
) {
  int tpb = 256;
  int blocks = (total_threads + tpb - 1) / tpb;
  flash_bevpool_sca_kernel<<<blocks, tpb>>>(
    num_channels, num_cameras, batch_size,
    num_levels, num_heads, num_points,
    epsilon,
    value, projection_matrices,
    spatial_shapes, level_start_index, image_size,
    sampling_offsets, attention_weights,
    grid_x, grid_y, grid_z,
    voxel_size_x, voxel_size_y, voxel_size_z,
    voxel_x_min, voxel_y_min, voxel_z_min,
    value_stride_n, out);
}

void flash_bevpool_sca_grad(
    int total_threads,
    int num_channels, int num_cameras, int batch_size,
    int num_levels, int num_heads, int num_points,
    float epsilon,
    const float* out_grad,
    const float* value,
    const float* projection_matrices,
    const int* spatial_shapes, const int* level_start_index,
    const int* image_size, const float* roi_range,
    const float* sampling_offsets, const float* attention_weights,
    int grid_x, int grid_y, int grid_z,
    int value_stride_n,
    float* value_grad, float* sampling_offsets_grad, float* attention_weights_grad
) {
  int tpb = 256;
  int blocks = (total_threads + tpb - 1) / tpb;
  flash_bevpool_sca_grad_kernel<<<blocks, tpb>>>(
    num_channels, num_cameras, batch_size,
    num_levels, num_heads, num_points,
    epsilon,
    out_grad, value, projection_matrices,
    spatial_shapes, level_start_index, image_size, roi_range,
    sampling_offsets, attention_weights,
    grid_x, grid_y, grid_z,
    value_stride_n,
    value_grad, sampling_offsets_grad, attention_weights_grad);
}
