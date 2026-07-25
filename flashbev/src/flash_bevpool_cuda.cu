#include <stdio.h>

#define FLASH_BEVPOOL_MAX_GRID_Z 64

__global__ void flash_bevpool_kernel(
    int num_channels,
    int num_cameras,
    int batch_size,
    float epsilon,
    const float *__restrict__ image_feats, // [B,N,H,W,C]
    const float *__restrict__ projection_matrices, // [B,N,3,4]
    const int *__restrict__ feature_size, // [B,N,2]
    const int *__restrict__ image_size, // [2] [image_height, image_width]
    int grid_x,
    int grid_y,
    int grid_z,
    float voxel_size_x,
    float voxel_size_y,
    float voxel_size_z,
    float voxel_x_min,
    float voxel_y_min,
    float voxel_z_min,
    float* __restrict__ out // [B,Y,X,C]
  )
{
  int thread_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (thread_index >= batch_size * grid_x * grid_y * num_channels) return;
  int channel_index = thread_index % num_channels;
  int batched_bev_index = thread_index / num_channels;
  
  int batch_idx = batched_bev_index / (grid_x * grid_y);
  int bev_index = batched_bev_index % (grid_x * grid_y);
  int x_idx = bev_index % grid_x;
  int y_idx = bev_index / grid_x;
  
  float voxel_x = voxel_x_min + (x_idx + 0.5f) * voxel_size_x;
  float voxel_y = voxel_y_min + (y_idx + 0.5f) * voxel_size_y;
  
  int image_height = image_size[0];
  int image_width = image_size[1];

  float out_val = 0.0f;
  const int num_proj_params = 12;
  const int batch_proj_base = batch_idx * num_cameras * num_proj_params;

  for (int z_idx = 0; z_idx < grid_z; z_idx++) {
    float voxel_z = voxel_z_min + (z_idx + 0.5f) * voxel_size_z;
    float accumulator = 0.0f;
    float camera_valid_count = 0.0f;

    for (int cam_idx = 0; cam_idx < num_cameras; cam_idx++) {
      const float* proj_base_ptr = projection_matrices + batch_proj_base + cam_idx * num_proj_params;

      float img_d = proj_base_ptr[8] * voxel_x + 
                    proj_base_ptr[9] * voxel_y + 
                    proj_base_ptr[10] * voxel_z + 
                    proj_base_ptr[11];
      
      if (img_d <= 0.0f) {
        continue;
      }
      
      float img_u = proj_base_ptr[0] * voxel_x + 
                    proj_base_ptr[1] * voxel_y + 
                    proj_base_ptr[2] * voxel_z + 
                    proj_base_ptr[3];
      float img_v = proj_base_ptr[4] * voxel_x + 
                    proj_base_ptr[5] * voxel_y + 
                    proj_base_ptr[6] * voxel_z + 
                    proj_base_ptr[7];
      
      float clamped_d = fmaxf(img_d, epsilon);
      img_u = img_u / clamped_d;
      img_v = img_v / clamped_d;

      int feat_h = feature_size[batch_idx * num_cameras * 2 + cam_idx * 2 + 0];
      int feat_w = feature_size[batch_idx * num_cameras * 2 + cam_idx * 2 + 1];
      
      float feat_u = img_u / image_width * feat_w;
      float feat_v = img_v / image_height * feat_h;
      
      if (feat_u < 0.0f || feat_u >= feat_w || feat_v < 0.0f || feat_v >= feat_h) {
        continue;
      }
      
      int batch_cam_idx = batch_idx * num_cameras + cam_idx;
      int feat_hw = feat_h * feat_w;

      int u0 = static_cast<int>(floorf(feat_u));
      int v0 = static_cast<int>(floorf(feat_v));
      float du = feat_u - u0;
      float dv = feat_v - v0;
      u0 = max(0, min(u0, feat_w - 1));
      int u1 = max(0, min(u0 + 1, feat_w - 1));
      v0 = max(0, min(v0, feat_h - 1));
      int v1 = max(0, min(v0 + 1, feat_h - 1));
      
      float w00 = (1.0f - du) * (1.0f - dv);
      float w01 = (1.0f - du) * dv;
      float w10 = du * (1.0f - dv);
      float w11 = du * dv;

      int idx00 = batch_cam_idx * feat_hw * num_channels + v0 * feat_w * num_channels + u0 * num_channels;
      int idx01 = batch_cam_idx * feat_hw * num_channels + v1 * feat_w * num_channels + u0 * num_channels;
      int idx10 = batch_cam_idx * feat_hw * num_channels + v0 * feat_w * num_channels + u1 * num_channels;
      int idx11 = batch_cam_idx * feat_hw * num_channels + v1 * feat_w * num_channels + u1 * num_channels;
      
      float feat_value = w00 * image_feats[idx00 + channel_index] +
                         w01 * image_feats[idx01 + channel_index] +
                         w10 * image_feats[idx10 + channel_index] +
                         w11 * image_feats[idx11 + channel_index];

      accumulator += feat_value;
      camera_valid_count += 1.0f;
    }
    if (camera_valid_count > 0.0f) {
      out_val += accumulator / camera_valid_count;
    }
  }

  int out_base =
  (grid_x * grid_y * num_channels) * batch_idx +
  (grid_x * num_channels) * y_idx +
  num_channels * x_idx;

  out[out_base + channel_index] = out_val;
}

__global__ void flash_bevpool_grad_kernel(
    int num_channels,
    int num_cameras,
    int batch_size,
    float epsilon,
    const float* out_grad,
    const float* image_feats,
    const float* projection_matrices,
    const int* feature_size,
    const int* image_size,
    const float* roi_range,
    int grid_x, // grid size x
    int grid_y, // grid size y
    int grid_z, // grid size z
    float* image_feats_grad
) {
  int thread_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (thread_index >= batch_size * grid_x * grid_y * num_channels) return;
  int channel_index = thread_index % num_channels;
  int batched_bev_index = thread_index / num_channels;
  
  int batch_idx = batched_bev_index / (grid_x * grid_y);
  int bev_index = batched_bev_index % (grid_x * grid_y);
  int x_idx = bev_index % grid_x;
  int y_idx = bev_index / grid_x;
  
  int out_offset = batch_idx * grid_x * grid_y * num_channels + 
                   y_idx * grid_x * num_channels + 
                   x_idx * num_channels + 
                   channel_index;
  float grad_out = out_grad[out_offset];
  
  float voxel_size_x = (roi_range[1] - roi_range[0]) / grid_x;
  float voxel_size_y = (roi_range[3] - roi_range[2]) / grid_y;
  float voxel_size_z = (roi_range[5] - roi_range[4]) / grid_z;
  
  float voxel_x = roi_range[0] + (x_idx + 0.5f) * voxel_size_x;
  float voxel_y = roi_range[2] + (y_idx + 0.5f) * voxel_size_y;
  
  const int num_proj_params = 12;
  const int batch_proj_base = batch_idx * num_cameras * num_proj_params;
  
  int valid_camera_count_per_z[FLASH_BEVPOOL_MAX_GRID_Z];
  for (int z_idx = 0; z_idx < grid_z && z_idx < FLASH_BEVPOOL_MAX_GRID_Z; z_idx++) {
    valid_camera_count_per_z[z_idx] = 0;
  }
  
  for (int z_idx = 0; z_idx < grid_z && z_idx < FLASH_BEVPOOL_MAX_GRID_Z; z_idx++) {
    float voxel_z = roi_range[4] + (z_idx + 0.5f) * voxel_size_z;
    for (int cam_idx = 0; cam_idx < num_cameras; cam_idx++) {
      const int proj_camera_offset = cam_idx * num_proj_params;
      
      float img_d = projection_matrices[batch_proj_base + proj_camera_offset + 8] * voxel_x + 
                     projection_matrices[batch_proj_base + proj_camera_offset + 9] * voxel_y + 
                     projection_matrices[batch_proj_base + proj_camera_offset + 10] * voxel_z + 
                     projection_matrices[batch_proj_base + proj_camera_offset + 11];
      
      if (img_d <= 0.0f) {
        continue;
      }
      
      float img_u = projection_matrices[batch_proj_base + proj_camera_offset + 0] * voxel_x + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 1] * voxel_y + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 2] * voxel_z + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 3];
      float img_v = projection_matrices[batch_proj_base + proj_camera_offset + 4] * voxel_x + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 5] * voxel_y + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 6] * voxel_z + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 7];
      
      float clamped_d = fmaxf(img_d, epsilon);
      img_u = img_u / clamped_d;
      img_v = img_v / clamped_d;
      
      int image_height = image_size[0];
      int image_width = image_size[1];
      
      int feat_h = feature_size[batch_idx * num_cameras * 2 + cam_idx * 2 + 0];
      int feat_w = feature_size[batch_idx * num_cameras * 2 + cam_idx * 2 + 1];
      
      float feat_u = img_u / image_width * feat_w;
      float feat_v = img_v / image_height * feat_h;
      
      if (feat_u < 0.0f || feat_u >= feat_w || feat_v < 0.0f || feat_v >= feat_h) {
        continue;
      }
      
      valid_camera_count_per_z[z_idx] += 1;
    }
  }
  
  for (int cam_idx = 0; cam_idx < num_cameras; cam_idx++) {
    const int proj_camera_offset = cam_idx * num_proj_params;
    
    for (int z_idx = 0; z_idx < grid_z; z_idx++) {
      float voxel_z = roi_range[4] + (z_idx + 0.5f) * voxel_size_z;
      
      float img_d = projection_matrices[batch_proj_base + proj_camera_offset + 8] * voxel_x + 
                     projection_matrices[batch_proj_base + proj_camera_offset + 9] * voxel_y + 
                     projection_matrices[batch_proj_base + proj_camera_offset + 10] * voxel_z + 
                     projection_matrices[batch_proj_base + proj_camera_offset + 11];
      
      if (img_d <= 0.0f) {
        continue;
      }
      
      float img_u = projection_matrices[batch_proj_base + proj_camera_offset + 0] * voxel_x + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 1] * voxel_y + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 2] * voxel_z + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 3];
      float img_v = projection_matrices[batch_proj_base + proj_camera_offset + 4] * voxel_x + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 5] * voxel_y + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 6] * voxel_z + 
                    projection_matrices[batch_proj_base + proj_camera_offset + 7];
      
      float clamped_d = fmaxf(img_d, epsilon);
      img_u = img_u / clamped_d;
      img_v = img_v / clamped_d;
      
      int image_height = image_size[0];
      int image_width = image_size[1];
      
      int feat_h = feature_size[batch_idx * num_cameras * 2 + cam_idx * 2 + 0];
      int feat_w = feature_size[batch_idx * num_cameras * 2 + cam_idx * 2 + 1];
      
      float feat_u = img_u / image_width * feat_w;
      float feat_v = img_v / image_height * feat_h;
      
      if (feat_u < 0.0f || feat_u >= feat_w || feat_v < 0.0f || feat_v >= feat_h) {
        continue;
      }
      
      int batch_cam_idx = batch_idx * num_cameras + cam_idx;
      int feat_hw = feat_h * feat_w;
      
      int u0 = static_cast<int>(floorf(feat_u));
      int v0 = static_cast<int>(floorf(feat_v));
      float du = feat_u - u0;
      float dv = feat_v - v0;
      u0 = max(0, min(u0, feat_w - 1));
      int u1 = max(0, min(u0 + 1, feat_w - 1));
      v0 = max(0, min(v0, feat_h - 1));
      int v1 = max(0, min(v0 + 1, feat_h - 1));
      
      float w00 = (1.0f - du) * (1.0f - dv);
      float w01 = (1.0f - du) * dv;
      float w10 = du * (1.0f - dv);
      float w11 = du * dv;
      
      int idx00 = batch_cam_idx * feat_hw * num_channels + v0 * feat_w * num_channels + u0 * num_channels + channel_index;
      int idx01 = batch_cam_idx * feat_hw * num_channels + v1 * feat_w * num_channels + u0 * num_channels + channel_index;
      int idx10 = batch_cam_idx * feat_hw * num_channels + v0 * feat_w * num_channels + u1 * num_channels + channel_index;
      int idx11 = batch_cam_idx * feat_hw * num_channels + v1 * feat_w * num_channels + u1 * num_channels + channel_index;
      
      float feat_value = w00 * image_feats[idx00] + w01 * image_feats[idx01] +
                         w10 * image_feats[idx10] + w11 * image_feats[idx11];

      float inv_valid_camera_count = (z_idx < FLASH_BEVPOOL_MAX_GRID_Z && valid_camera_count_per_z[z_idx] > 0) ? 1.0f / valid_camera_count_per_z[z_idx] : 0.0f;
      float weight = grad_out * inv_valid_camera_count;

      atomicAdd(&image_feats_grad[idx00], weight * w00);
      atomicAdd(&image_feats_grad[idx01], weight * w01);
      atomicAdd(&image_feats_grad[idx10], weight * w10);
      atomicAdd(&image_feats_grad[idx11], weight * w11);
    }
  }
}

void flash_bevpool(
    int total_threads,
    int num_channels,
    int num_cameras,
    int batch_size,
    float epsilon,
    const float* image_feats,
    const float* projection_matrices,
    const int* feature_size,
    const int* image_size,
    int grid_x,
    int grid_y,
    int grid_z,
    float voxel_size_x,
    float voxel_size_y,
    float voxel_size_z,
    float voxel_x_min,
    float voxel_y_min,
    float voxel_z_min,
    float* out
  ) {
  int threads_per_block = 256;
  int num_blocks = (total_threads + threads_per_block - 1) / threads_per_block;

  flash_bevpool_kernel<<<num_blocks, threads_per_block, 0>>>(
    num_channels,
    num_cameras,
    batch_size,
    epsilon,
    image_feats,
    projection_matrices,
    feature_size,
    image_size,
    grid_x,
    grid_y,
    grid_z,
    voxel_size_x,
    voxel_size_y,
    voxel_size_z,
    voxel_x_min,
    voxel_y_min,
    voxel_z_min,
    out
  );
}

void flash_bevpool_grad(
    int total_threads,
    int num_channels,
    int num_cameras,
    int batch_size,
    float epsilon,
    const float* out_grad,
    const float* image_feats,
    const float* projection_matrices,
    const int* feature_size,
    const int* image_size,
    const float* roi_range,
    int grid_x,
    int grid_y,
    int grid_z,
    float* image_feats_grad
  ) {
  int threads_per_block = 256;
  int num_blocks = (total_threads + threads_per_block - 1) / threads_per_block;

  flash_bevpool_grad_kernel<<<num_blocks, threads_per_block>>>(
    num_channels,
    num_cameras,
    batch_size,
    epsilon,
    out_grad,
    image_feats,
    projection_matrices,
    feature_size,
    image_size,
    roi_range,
    grid_x,
    grid_y,
    grid_z,
    image_feats_grad
  );
}
