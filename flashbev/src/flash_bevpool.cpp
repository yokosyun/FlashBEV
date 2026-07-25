#include <torch/torch.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>

// CUDA function declarations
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
);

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
);

// BEVFormer-faithful variant (FlashSCA).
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
);

void flash_bevpool_sca_grad(
  int total_threads,
  int num_channels, int num_cameras, int batch_size,
  int num_levels, int num_heads, int num_points,
  float epsilon,
  const float* out_grad, const float* value, const float* projection_matrices,
  const int* spatial_shapes, const int* level_start_index,
  const int* image_size, const float* roi_range,
  const float* sampling_offsets, const float* attention_weights,
  int grid_x, int grid_y, int grid_z,
  int value_stride_n,
  float* value_grad, float* sampling_offsets_grad, float* attention_weights_grad
);

// Read [grid_x, grid_y, grid_z] from _grid_size (host or device). Defined below.
static void parse_grid_size(const at::Tensor& _grid_size, int& gx, int& gy, int& gz);

void flash_bevpool_forward(
  const at::Tensor _image_feats,
  const at::Tensor _projection_matrices,
  const at::Tensor _feature_size,
  const at::Tensor _image_size,
  const at::Tensor _grid_size,
  float voxel_size_x,
  float voxel_size_y,
  float voxel_size_z,
  float voxel_x_min,
  float voxel_y_min,
  float voxel_z_min,
  at::Tensor _out,
  int total_threads,
  float epsilon = 1e-6f
) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(_image_feats));

  // Get tensor dimensions
  int batch_size = _image_feats.size(0);
  int num_cameras = _image_feats.size(1);
  int num_channels = _image_feats.size(-1);

  // Get tensor data pointers
  const float* image_feats = _image_feats.data_ptr<float>();
  const float* projection_matrices = _projection_matrices.data_ptr<float>();
  const int* feature_size = _feature_size.data_ptr<int>();
  const int* image_size = _image_size.data_ptr<int>();
  float* out = _out.data_ptr<float>();
  
  int grid_x, grid_y, grid_z;
  parse_grid_size(_grid_size, grid_x, grid_y, grid_z);
  
  flash_bevpool(
    total_threads,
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

void flash_bevpool_backward(
  const at::Tensor _out_grad,
  const at::Tensor _image_feats,
  const at::Tensor _projection_matrices,
  const at::Tensor _feature_size,
  const at::Tensor _image_size,
  const at::Tensor _roi_range,
  const at::Tensor _grid_size,
  at::Tensor _image_feats_grad,
  int total_threads,
  float epsilon = 1e-6f
) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(_out_grad));
  
  int batch_size = _image_feats.size(0);
  int num_cameras = _image_feats.size(1);
  int num_channels = _image_feats.size(-1);
  
  const float* out_grad = _out_grad.data_ptr<float>();
  const float* image_feats = _image_feats.data_ptr<float>();
  const float* projection_matrices = _projection_matrices.data_ptr<float>();
  const int* feature_size = _feature_size.data_ptr<int>();
  const int* image_size = _image_size.data_ptr<int>();
  const float* roi_range = _roi_range.data_ptr<float>();
  float* image_feats_grad = _image_feats_grad.data_ptr<float>();
  
  int grid_x, grid_y, grid_z;
  parse_grid_size(_grid_size, grid_x, grid_y, grid_z);
  
  flash_bevpool_grad(
    total_threads,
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

// ---- shared helper ----------------------------------------------------------

static void parse_grid_size(const at::Tensor& _grid_size, int& gx, int& gy, int& gz) {
  if (_grid_size.is_cuda()) {
    int host[3];
    cudaMemcpy(host, _grid_size.data_ptr<int>(), 3 * sizeof(int), cudaMemcpyDeviceToHost);
    gx = host[0]; gy = host[1]; gz = host[2];
  } else {
    const int* g = _grid_size.data_ptr<int>();
    gx = g[0]; gy = g[1]; gz = g[2];
  }
}

// ---- BEVFormer-faithful variant bindings -----------------------------------

void flash_bevpool_sca_forward(
    const at::Tensor _value,
    const at::Tensor _projection_matrices,
    const at::Tensor _spatial_shapes,
    const at::Tensor _level_start_index,
    const at::Tensor _image_size,
    const at::Tensor _grid_size,
    const at::Tensor _sampling_offsets,    // [B,Y,X,H,L,P,Z,2]
    const at::Tensor _attention_weights,   // [B,Y,X,H,L,P,Z]
    int num_heads,
    float voxel_size_x, float voxel_size_y, float voxel_size_z,
    float voxel_x_min, float voxel_y_min, float voxel_z_min,
    at::Tensor _out, int total_threads, float epsilon = 1e-6f
) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(_value));
  int batch_size = _value.size(0);
  int num_cameras = _value.size(1);
  int value_stride_n = _value.size(2);
  int num_channels = _value.size(-1);
  int num_levels = _spatial_shapes.size(0);
  int num_points = _sampling_offsets.size(5);  // P (pre-Z)
  int gx, gy, gz; parse_grid_size(_grid_size, gx, gy, gz);
  flash_bevpool_sca(
    total_threads, num_channels, num_cameras, batch_size,
    num_levels, num_heads, num_points, epsilon,
    _value.data_ptr<float>(), _projection_matrices.data_ptr<float>(),
    _spatial_shapes.data_ptr<int>(), _level_start_index.data_ptr<int>(),
    _image_size.data_ptr<int>(),
    _sampling_offsets.data_ptr<float>(), _attention_weights.data_ptr<float>(),
    gx, gy, gz,
    voxel_size_x, voxel_size_y, voxel_size_z,
    voxel_x_min, voxel_y_min, voxel_z_min,
    value_stride_n,
    _out.data_ptr<float>());
}

void flash_bevpool_sca_backward(
    const at::Tensor _out_grad,
    const at::Tensor _value,
    const at::Tensor _projection_matrices,
    const at::Tensor _spatial_shapes,
    const at::Tensor _level_start_index,
    const at::Tensor _image_size,
    const at::Tensor _roi_range,
    const at::Tensor _grid_size,
    const at::Tensor _sampling_offsets,
    const at::Tensor _attention_weights,
    int num_heads,
    at::Tensor _value_grad,
    at::Tensor _sampling_offsets_grad,
    at::Tensor _attention_weights_grad,
    int total_threads, float epsilon = 1e-6f
) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(_out_grad));
  int batch_size = _value.size(0);
  int num_cameras = _value.size(1);
  int value_stride_n = _value.size(2);
  int num_channels = _value.size(-1);
  int num_levels = _spatial_shapes.size(0);
  int num_points = _sampling_offsets.size(5);
  int gx, gy, gz; parse_grid_size(_grid_size, gx, gy, gz);
  flash_bevpool_sca_grad(
    total_threads, num_channels, num_cameras, batch_size,
    num_levels, num_heads, num_points, epsilon,
    _out_grad.data_ptr<float>(), _value.data_ptr<float>(),
    _projection_matrices.data_ptr<float>(),
    _spatial_shapes.data_ptr<int>(), _level_start_index.data_ptr<int>(),
    _image_size.data_ptr<int>(), _roi_range.data_ptr<float>(),
    _sampling_offsets.data_ptr<float>(), _attention_weights.data_ptr<float>(),
    gx, gy, gz,
    value_stride_n,
    _value_grad.data_ptr<float>(),
    _sampling_offsets_grad.data_ptr<float>(),
    _attention_weights_grad.data_ptr<float>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("flash_bevpool_forward", &flash_bevpool_forward, "flash_bevpool_forward");
  m.def("flash_bevpool_backward", &flash_bevpool_backward, "flash_bevpool_backward");
  m.def("flash_bevpool_sca_forward", &flash_bevpool_sca_forward, "flash_bevpool_sca_forward");
  m.def("flash_bevpool_sca_backward", &flash_bevpool_sca_backward, "flash_bevpool_sca_backward");
}


