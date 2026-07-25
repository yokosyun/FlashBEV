// Copyright 2026 Shunsuke Yokokawa
// SPDX-License-Identifier: Apache-2.0

#include "inference_plugin.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstring>
#include <exception>

#include "inference_kernel.hpp"

namespace flashbev::tensorrt::plugins::flash_bevpool_sca {

namespace nv = nvinfer1;

namespace {
constexpr const char *kPluginName = "flash_bevpool_sca";
constexpr const char *kPluginVersion = "1";
} // namespace

nv::PluginFieldCollection FlashBEVPoolSCAPluginCreator::fc_{};
std::vector<nv::PluginField> FlashBEVPoolSCAPluginCreator::attrs_;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

FlashBEVPoolSCAPlugin::FlashBEVPoolSCAPlugin(
    const std::string &name, int grid_x, int grid_y, int grid_z,
    std::array<float, 6> roi_range, int image_h, int image_w,
    int num_heads, int num_levels,
    const std::vector<int> &spatial_shapes,
    const std::vector<int> &level_start_index,
    float epsilon)
    : name_(name) {
  params_.grid_x = grid_x;
  params_.grid_y = grid_y;
  params_.grid_z = grid_z;
  params_.image_h = image_h;
  params_.image_w = image_w;
  params_.num_heads = num_heads;
  params_.num_levels = num_levels;
  params_.epsilon = epsilon;
  params_.roi_range = roi_range;
  params_.spatial_shapes.fill(0);
  params_.level_start_index.fill(0);
  for (int i = 0; i < num_levels && i < kMaxLevels; ++i) {
    params_.spatial_shapes[i * 2 + 0] = spatial_shapes[i * 2 + 0];
    params_.spatial_shapes[i * 2 + 1] = spatial_shapes[i * 2 + 1];
    params_.level_start_index[i] = level_start_index[i];
  }
}

FlashBEVPoolSCAPlugin::FlashBEVPoolSCAPlugin(const std::string &name,
                                             const void *buffer, size_t)
    : name_(name) {
  std::memcpy(&params_, buffer, sizeof(params_));
}

FlashBEVPoolSCAPlugin::~FlashBEVPoolSCAPlugin() {
  if (spatial_shapes_dev_ != nullptr) {
    cudaFree(spatial_shapes_dev_);
    spatial_shapes_dev_ = nullptr;
  }
  if (level_start_index_dev_ != nullptr) {
    cudaFree(level_start_index_dev_);
    level_start_index_dev_ = nullptr;
  }
}

const char *FlashBEVPoolSCAPlugin::getPluginType() const noexcept { return kPluginName; }
const char *FlashBEVPoolSCAPlugin::getPluginVersion() const noexcept { return kPluginVersion; }
int32_t FlashBEVPoolSCAPlugin::getNbOutputs() const noexcept { return 1; }
size_t FlashBEVPoolSCAPlugin::getSerializationSize() const noexcept { return sizeof(params_); }
const char *FlashBEVPoolSCAPlugin::getPluginNamespace() const noexcept { return namespace_.c_str(); }

nv::DataType
FlashBEVPoolSCAPlugin::getOutputDataType(int32_t, nv::DataType const *input_types,
                                         int32_t) const noexcept {
  return input_types[0];  // out matches value dtype
}

nv::DimsExprs FlashBEVPoolSCAPlugin::getOutputDimensions(
    int32_t, const nv::DimsExprs *inputs, int32_t,
    nv::IExprBuilder &expr_builder) noexcept {
  // inputs[0] is value [B, N, total_HW, C]. Output [B, Y, X, C].
  nv::DimsExprs out_dims;
  out_dims.nbDims = 4;
  out_dims.d[0] = inputs[0].d[0];
  out_dims.d[1] = expr_builder.constant(params_.grid_y);
  out_dims.d[2] = expr_builder.constant(params_.grid_x);
  out_dims.d[3] = inputs[0].d[3];
  return out_dims;
}

size_t FlashBEVPoolSCAPlugin::getWorkspaceSize(const nv::PluginTensorDesc *, int32_t,
                                                const nv::PluginTensorDesc *,
                                                int32_t) const noexcept {
  return 0;
}

int32_t FlashBEVPoolSCAPlugin::initialize() noexcept {
  const size_t ss_bytes = sizeof(int) * 2 * params_.num_levels;
  const size_t lsi_bytes = sizeof(int) * params_.num_levels;
  if (cudaMalloc(reinterpret_cast<void **>(&spatial_shapes_dev_), ss_bytes) != cudaSuccess) return 1;
  if (cudaMalloc(reinterpret_cast<void **>(&level_start_index_dev_), lsi_bytes) != cudaSuccess) return 1;
  if (cudaMemcpy(spatial_shapes_dev_, params_.spatial_shapes.data(),
                 ss_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return 1;
  if (cudaMemcpy(level_start_index_dev_, params_.level_start_index.data(),
                 lsi_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return 1;
  return 0;
}

void FlashBEVPoolSCAPlugin::terminate() noexcept {
  if (spatial_shapes_dev_ != nullptr) {
    cudaFree(spatial_shapes_dev_);
    spatial_shapes_dev_ = nullptr;
  }
  if (level_start_index_dev_ != nullptr) {
    cudaFree(level_start_index_dev_);
    level_start_index_dev_ = nullptr;
  }
}

void FlashBEVPoolSCAPlugin::serialize(void *buffer) const noexcept {
  std::memcpy(buffer, &params_, sizeof(params_));
}

void FlashBEVPoolSCAPlugin::destroy() noexcept { delete this; }

int32_t FlashBEVPoolSCAPlugin::enqueue(const nv::PluginTensorDesc *input_desc,
                                       const nv::PluginTensorDesc *,
                                       const void *const *inputs,
                                       void *const *outputs, void *,
                                       cudaStream_t stream) noexcept {
  // input_desc[0] = value [B, N, total_HW, C]
  // input_desc[1] = projection_matrices [B, N, 3, 4]
  // input_desc[2] = sampling_offsets [B, Y, X, H, L, P, Z, 2]
  // input_desc[3] = attention_weights [B, Y, X, H, L, P, Z]
  if ((input_desc[0].type != nv::DataType::kFLOAT &&
       input_desc[0].type != nv::DataType::kHALF) ||
      input_desc[1].type != input_desc[0].type ||
      input_desc[2].type != input_desc[0].type ||
      input_desc[3].type != input_desc[0].type) {
    return 1;
  }

  const int batch_size = input_desc[0].dims.d[0];
  const int num_cameras = input_desc[0].dims.d[1];
  const int total_hw = input_desc[0].dims.d[2];
  const int num_channels = input_desc[0].dims.d[3];
  // sampling_offsets shape [B, Y, X, H, L, P, Z, 2] → P at dim 5
  const int num_points = input_desc[2].dims.d[5];

  // Lazy-init device-side static arrays. TRT may clone the plugin and skip
  // initialize() on the clone, leaving these NULL.
  if (spatial_shapes_dev_ == nullptr || level_start_index_dev_ == nullptr) {
    if (initialize() != 0) return 1;
  }

  const float voxel_size_x =
      (params_.roi_range[1] - params_.roi_range[0]) / static_cast<float>(params_.grid_x);
  const float voxel_size_y =
      (params_.roi_range[3] - params_.roi_range[2]) / static_cast<float>(params_.grid_y);
  const float voxel_size_z =
      (params_.roi_range[5] - params_.roi_range[4]) / static_cast<float>(params_.grid_z);

  const auto status = flashBEVPoolSCAForward(
      inputs[0], inputs[1], inputs[2], inputs[3],
      spatial_shapes_dev_, level_start_index_dev_,
      batch_size, num_cameras, total_hw, num_channels,
      params_.num_levels, params_.num_heads, num_points,
      params_.grid_x, params_.grid_y, params_.grid_z,
      params_.image_h, params_.image_w,
      voxel_size_x, voxel_size_y, voxel_size_z,
      params_.roi_range[0], params_.roi_range[2], params_.roi_range[4],
      params_.epsilon,
      input_desc[0].type == nv::DataType::kHALF,
      outputs[0], stream);

  return status == cudaSuccess ? 0 : 1;
}

nv::IPluginV2DynamicExt *FlashBEVPoolSCAPlugin::clone() const noexcept {
  try {
    auto *p = new FlashBEVPoolSCAPlugin(name_, &params_, sizeof(params_));
    p->setPluginNamespace(namespace_.c_str());
    return p;
  } catch (const std::exception &) {
    return nullptr;
  }
}

bool FlashBEVPoolSCAPlugin::supportsFormatCombination(
    int32_t pos, const nv::PluginTensorDesc *in_outs, int32_t,
    int32_t) noexcept {
  const auto &t = in_outs[pos];
  switch (pos) {
  case 0:
  case 1:
  case 2:
  case 3:
    return (t.type == nv::DataType::kFLOAT || t.type == nv::DataType::kHALF) &&
           t.format == nv::TensorFormat::kLINEAR &&
           t.type == in_outs[0].type;
  case 4:
    return t.type == in_outs[0].type && t.format == in_outs[0].format;
  default:
    return false;
  }
}

void FlashBEVPoolSCAPlugin::configurePlugin(const nv::DynamicPluginTensorDesc *,
                                            int32_t,
                                            const nv::DynamicPluginTensorDesc *,
                                            int32_t) noexcept {}

void FlashBEVPoolSCAPlugin::setPluginNamespace(const char *ns) noexcept { namespace_ = ns; }
void FlashBEVPoolSCAPlugin::attachToContext(cudnnContext *, cublasContext *,
                                             nv::IGpuAllocator *) noexcept {}
void FlashBEVPoolSCAPlugin::detachFromContext() noexcept {}

FlashBEVPoolSCAPluginCreator::FlashBEVPoolSCAPluginCreator() {
  attrs_.emplace_back(nv::PluginField("grid_x", nullptr, nv::PluginFieldType::kINT32, 1));
  attrs_.emplace_back(nv::PluginField("grid_y", nullptr, nv::PluginFieldType::kINT32, 1));
  attrs_.emplace_back(nv::PluginField("grid_z", nullptr, nv::PluginFieldType::kINT32, 1));
  attrs_.emplace_back(nv::PluginField("image_h", nullptr, nv::PluginFieldType::kINT32, 1));
  attrs_.emplace_back(nv::PluginField("image_w", nullptr, nv::PluginFieldType::kINT32, 1));
  attrs_.emplace_back(nv::PluginField("num_heads", nullptr, nv::PluginFieldType::kINT32, 1));
  attrs_.emplace_back(nv::PluginField("num_levels", nullptr, nv::PluginFieldType::kINT32, 1));
  attrs_.emplace_back(nv::PluginField("roi_range", nullptr, nv::PluginFieldType::kFLOAT32, 6));
  attrs_.emplace_back(nv::PluginField("spatial_shapes", nullptr, nv::PluginFieldType::kINT32, 0));
  attrs_.emplace_back(nv::PluginField("level_start_index", nullptr, nv::PluginFieldType::kINT32, 0));
  attrs_.emplace_back(nv::PluginField("epsilon", nullptr, nv::PluginFieldType::kFLOAT32, 1));
  fc_.nbFields = static_cast<int>(attrs_.size());
  fc_.fields = attrs_.data();
}

const char *FlashBEVPoolSCAPluginCreator::getPluginName() const noexcept { return kPluginName; }
const char *FlashBEVPoolSCAPluginCreator::getPluginVersion() const noexcept { return kPluginVersion; }
const nv::PluginFieldCollection *FlashBEVPoolSCAPluginCreator::getFieldNames() noexcept { return &fc_; }
const char *FlashBEVPoolSCAPluginCreator::getPluginNamespace() const noexcept { return namespace_.c_str(); }

nv::IPluginV2 *FlashBEVPoolSCAPluginCreator::createPlugin(
    const char *name, const nv::PluginFieldCollection *fc) noexcept {
  int grid_x = 0, grid_y = 0, grid_z = 0, image_h = 0, image_w = 0;
  int num_heads = 0, num_levels = 0;
  float epsilon = 1.0e-6F;
  std::array<float, 6> roi_range{};
  std::vector<int> spatial_shapes;
  std::vector<int> level_start_index;

  for (int i = 0; i < fc->nbFields; ++i) {
    const std::string fname(fc->fields[i].name);
    const auto *fdata = fc->fields[i].data;
    const int len = fc->fields[i].length;
    if (fname == "grid_x") grid_x = *static_cast<const int *>(fdata);
    else if (fname == "grid_y") grid_y = *static_cast<const int *>(fdata);
    else if (fname == "grid_z") grid_z = *static_cast<const int *>(fdata);
    else if (fname == "image_h") image_h = *static_cast<const int *>(fdata);
    else if (fname == "image_w") image_w = *static_cast<const int *>(fdata);
    else if (fname == "num_heads") num_heads = *static_cast<const int *>(fdata);
    else if (fname == "num_levels") num_levels = *static_cast<const int *>(fdata);
    else if (fname == "epsilon") epsilon = *static_cast<const float *>(fdata);
    else if (fname == "roi_range") {
      const auto *p = static_cast<const float *>(fdata);
      std::copy_n(p, 6, roi_range.begin());
    }
    else if (fname == "spatial_shapes") {
      const auto *p = static_cast<const int *>(fdata);
      spatial_shapes.assign(p, p + len);
    }
    else if (fname == "level_start_index") {
      const auto *p = static_cast<const int *>(fdata);
      level_start_index.assign(p, p + len);
    }
  }

  try {
    auto *plugin = new FlashBEVPoolSCAPlugin(
        name, grid_x, grid_y, grid_z, roi_range, image_h, image_w,
        num_heads, num_levels, spatial_shapes, level_start_index, epsilon);
    plugin->setPluginNamespace(namespace_.c_str());
    return plugin;
  } catch (const std::exception &) {
    return nullptr;
  }
}

nv::IPluginV2 *FlashBEVPoolSCAPluginCreator::deserializePlugin(
    const char *name, const void *serial_data, size_t serial_length) noexcept {
  try {
    auto *plugin = new FlashBEVPoolSCAPlugin(name, serial_data, serial_length);
    plugin->setPluginNamespace(namespace_.c_str());
    return plugin;
  } catch (const std::exception &) {
    return nullptr;
  }
}

void FlashBEVPoolSCAPluginCreator::setPluginNamespace(const char *ns) noexcept {
  namespace_ = ns;
}

#pragma GCC diagnostic pop

} // namespace flashbev::tensorrt::plugins::flash_bevpool_sca
