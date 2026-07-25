// Copyright 2026 Shunsuke Yokokawa
// SPDX-License-Identifier: Apache-2.0

#include "inference_plugin.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <map>

#include "inference_kernel.hpp"

namespace flashbev::tensorrt::plugins::flash_bevpool {

namespace nv = nvinfer1;

namespace {

constexpr const char *kPluginName = "flash_bevpool";
constexpr const char *kPluginVersion = "1";

} // namespace

nv::PluginFieldCollection FlashBEVPoolPluginCreator::fc_{};
std::vector<nv::PluginField> FlashBEVPoolPluginCreator::attrs_;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

FlashBEVPoolPlugin::FlashBEVPoolPlugin(const std::string &name, int grid_x,
                                       int grid_y, int grid_z,
                                       std::array<float, 6> roi_range,
                                       float epsilon, int depth_distribution)
    : name_(name) {
  params_.grid_x = grid_x;
  params_.grid_y = grid_y;
  params_.grid_z = grid_z;
  params_.roi_range = roi_range;
  params_.epsilon = epsilon;
  params_.depth_distribution = depth_distribution;
}

FlashBEVPoolPlugin::FlashBEVPoolPlugin(const std::string &name,
                                       const void *buffer, size_t)
    : name_(name) {
  std::memcpy(&params_, buffer, sizeof(params_));
}

FlashBEVPoolPlugin::~FlashBEVPoolPlugin() = default;

const char *FlashBEVPoolPlugin::getPluginType() const noexcept {
  return kPluginName;
}

const char *FlashBEVPoolPlugin::getPluginVersion() const noexcept {
  return kPluginVersion;
}

int32_t FlashBEVPoolPlugin::getNbOutputs() const noexcept { return 1; }

size_t FlashBEVPoolPlugin::getSerializationSize() const noexcept {
  return sizeof(params_);
}

const char *FlashBEVPoolPlugin::getPluginNamespace() const noexcept {
  return namespace_.c_str();
}

nv::DataType
FlashBEVPoolPlugin::getOutputDataType(int32_t, nv::DataType const *input_types,
                                      int32_t) const noexcept {
  return input_types[0];
}

nv::DimsExprs FlashBEVPoolPlugin::getOutputDimensions(
    int32_t, const nv::DimsExprs *inputs, int32_t,
    nv::IExprBuilder &expr_builder) noexcept {
  nv::DimsExprs output_dims;
  output_dims.nbDims = 4;
  output_dims.d[0] = inputs[0].d[0];
  output_dims.d[1] = expr_builder.constant(params_.grid_y);
  output_dims.d[2] = expr_builder.constant(params_.grid_x);
  output_dims.d[3] = inputs[0].d[4];
  return output_dims;
}

size_t FlashBEVPoolPlugin::getWorkspaceSize(const nv::PluginTensorDesc *,
                                            int32_t,
                                            const nv::PluginTensorDesc *,
                                            int32_t) const noexcept {
  return 0;
}

int32_t FlashBEVPoolPlugin::initialize() noexcept { return 0; }

void FlashBEVPoolPlugin::terminate() noexcept {}

void FlashBEVPoolPlugin::serialize(void *buffer) const noexcept {
  std::memcpy(buffer, &params_, sizeof(params_));
}

void FlashBEVPoolPlugin::destroy() noexcept { delete this; }

int32_t FlashBEVPoolPlugin::enqueue(const nv::PluginTensorDesc *input_desc,
                                    const nv::PluginTensorDesc *,
                                    const void *const *inputs,
                                    void *const *outputs, void *,
                                    cudaStream_t stream) noexcept {
  if ((input_desc[0].type != nv::DataType::kFLOAT &&
       input_desc[0].type != nv::DataType::kHALF) ||
      input_desc[1].type != input_desc[0].type ||
      input_desc[4].type != input_desc[0].type) {
    return 1;
  }

  const int batch_size = input_desc[0].dims.d[0];
  const int num_cameras = input_desc[0].dims.d[1];
  const int feat_height = input_desc[0].dims.d[2];
  const int feat_width = input_desc[0].dims.d[3];
  const int num_channels = input_desc[0].dims.d[4];

  const auto status = flashBEVPoolForward(
      inputs[0], inputs[1], static_cast<const int *>(inputs[2]),
      static_cast<const int *>(inputs[3]), inputs[4], batch_size, num_cameras,
      feat_height, feat_width, num_channels, params_.grid_x, params_.grid_y,
      params_.grid_z, params_.roi_range.data(), params_.epsilon,
      params_.depth_distribution, input_desc[0].type == nv::DataType::kHALF,
      outputs[0], stream);

  return status == cudaSuccess ? 0 : 1;
}

nv::IPluginV2DynamicExt *FlashBEVPoolPlugin::clone() const noexcept {
  try {
    auto *plugin = new FlashBEVPoolPlugin(name_, &params_, sizeof(params_));
    plugin->setPluginNamespace(namespace_.c_str());
    return plugin;
  } catch (const std::exception &) {
    return nullptr;
  }
}

bool FlashBEVPoolPlugin::supportsFormatCombination(
    int32_t pos, const nv::PluginTensorDesc *in_outs, int32_t,
    int32_t) noexcept {
  const auto &tensor = in_outs[pos];
  switch (pos) {
  case 0:
    return (tensor.type == nv::DataType::kFLOAT ||
            tensor.type == nv::DataType::kHALF) &&
           tensor.format == nv::TensorFormat::kLINEAR;
  case 1:
    return tensor.type == in_outs[0].type &&
           tensor.format == nv::TensorFormat::kLINEAR;
  case 2:
  case 3:
    return tensor.type == nv::DataType::kINT32 &&
           tensor.format == nv::TensorFormat::kLINEAR;
  case 4:
    return tensor.type == in_outs[0].type &&
           tensor.format == nv::TensorFormat::kLINEAR;
  case 5:
    return tensor.type == in_outs[0].type && tensor.format == in_outs[0].format;
  default:
    return false;
  }
}

void FlashBEVPoolPlugin::configurePlugin(const nv::DynamicPluginTensorDesc *,
                                         int32_t,
                                         const nv::DynamicPluginTensorDesc *,
                                         int32_t) noexcept {}

void FlashBEVPoolPlugin::setPluginNamespace(
    const char *plugin_namespace) noexcept {
  namespace_ = plugin_namespace;
}

void FlashBEVPoolPlugin::attachToContext(cudnnContext *, cublasContext *,
                                         nv::IGpuAllocator *) noexcept {}

void FlashBEVPoolPlugin::detachFromContext() noexcept {}

FlashBEVPoolPluginCreator::FlashBEVPoolPluginCreator() {
  attrs_.emplace_back(
      nv::PluginField("grid_x", nullptr, nv::PluginFieldType::kINT32, 1));
  attrs_.emplace_back(
      nv::PluginField("grid_y", nullptr, nv::PluginFieldType::kINT32, 1));
  attrs_.emplace_back(
      nv::PluginField("grid_z", nullptr, nv::PluginFieldType::kINT32, 1));
  attrs_.emplace_back(
      nv::PluginField("roi_range", nullptr, nv::PluginFieldType::kFLOAT32, 6));
  attrs_.emplace_back(
      nv::PluginField("epsilon", nullptr, nv::PluginFieldType::kFLOAT32, 1));
  attrs_.emplace_back(nv::PluginField("depth_distribution", nullptr,
                                      nv::PluginFieldType::kINT32, 1));
  fc_.nbFields = static_cast<int>(attrs_.size());
  fc_.fields = attrs_.data();
}

const char *FlashBEVPoolPluginCreator::getPluginName() const noexcept {
  return kPluginName;
}

const char *FlashBEVPoolPluginCreator::getPluginVersion() const noexcept {
  return kPluginVersion;
}

const nv::PluginFieldCollection *
FlashBEVPoolPluginCreator::getFieldNames() noexcept {
  return &fc_;
}

const char *FlashBEVPoolPluginCreator::getPluginNamespace() const noexcept {
  return namespace_.c_str();
}

nv::IPluginV2 *FlashBEVPoolPluginCreator::createPlugin(
    const char *name, const nv::PluginFieldCollection *fc) noexcept {
  int grid_x = 0;
  int grid_y = 0;
  int grid_z = 0;
  int depth_distribution = 0;
  float epsilon = 1.0e-6F;
  std::array<float, 6> roi_range{};

  for (int index = 0; index < fc->nbFields; ++index) {
    const auto field_name = std::string(fc->fields[index].name);
    if (field_name == "grid_x") {
      grid_x = *static_cast<const int *>(fc->fields[index].data);
    } else if (field_name == "grid_y") {
      grid_y = *static_cast<const int *>(fc->fields[index].data);
    } else if (field_name == "grid_z") {
      grid_z = *static_cast<const int *>(fc->fields[index].data);
    } else if (field_name == "epsilon") {
      epsilon = *static_cast<const float *>(fc->fields[index].data);
    } else if (field_name == "depth_distribution") {
      depth_distribution = *static_cast<const int *>(fc->fields[index].data);
    } else if (field_name == "roi_range") {
      const auto *roi_data = static_cast<const float *>(fc->fields[index].data);
      std::copy_n(roi_data, roi_range.size(), roi_range.begin());
    }
  }

  try {
    auto *plugin = new FlashBEVPoolPlugin(
        name, grid_x, grid_y, grid_z, roi_range, epsilon, depth_distribution);
    plugin->setPluginNamespace(namespace_.c_str());
    return plugin;
  } catch (const std::exception &) {
    return nullptr;
  }
}

nv::IPluginV2 *FlashBEVPoolPluginCreator::deserializePlugin(
    const char *name, const void *serial_data, size_t serial_length) noexcept {
  try {
    auto *plugin = new FlashBEVPoolPlugin(name, serial_data, serial_length);
    plugin->setPluginNamespace(namespace_.c_str());
    return plugin;
  } catch (const std::exception &) {
    return nullptr;
  }
}

void FlashBEVPoolPluginCreator::setPluginNamespace(
    const char *plugin_namespace) noexcept {
  namespace_ = plugin_namespace;
}

#pragma GCC diagnostic pop

} // namespace flashbev::tensorrt::plugins::flash_bevpool
