// Copyright 2026 Shunsuke Yokokawa
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <NvInfer.h>
#include <NvInferRuntime.h>

#include <array>
#include <string>
#include <vector>

namespace flashbev::tensorrt::plugins::flash_bevpool {

namespace nv = nvinfer1;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

class FlashBEVPoolPlugin final : public nv::IPluginV2DynamicExt {
  using nv::IPluginV2Ext::configurePlugin;
  using nv::IPluginV2Ext::enqueue;
  using nv::IPluginV2Ext::getOutputDimensions;
  using nv::IPluginV2Ext::getWorkspaceSize;

public:
  FlashBEVPoolPlugin() = delete;
  FlashBEVPoolPlugin(const std::string &name, int grid_x, int grid_y,
                     int grid_z, std::array<float, 6> roi_range, float epsilon,
                     int depth_distribution);
  FlashBEVPoolPlugin(const std::string &name, const void *buffer,
                     size_t length);

  ~FlashBEVPoolPlugin() override;

  const char *getPluginType() const noexcept override;
  const char *getPluginVersion() const noexcept override;
  int32_t getNbOutputs() const noexcept override;
  size_t getSerializationSize() const noexcept override;
  const char *getPluginNamespace() const noexcept override;
  nv::DataType getOutputDataType(int32_t index, nv::DataType const *input_types,
                                 int32_t nb_inputs) const noexcept override;
  nv::DimsExprs
  getOutputDimensions(int32_t output_index, const nv::DimsExprs *input,
                      int32_t nb_inputs,
                      nv::IExprBuilder &expr_builder) noexcept override;
  size_t getWorkspaceSize(const nv::PluginTensorDesc *inputs, int32_t nb_inputs,
                          const nv::PluginTensorDesc *outputs,
                          int32_t nb_outputs) const noexcept override;
  int32_t initialize() noexcept override;
  void terminate() noexcept override;
  void serialize(void *buffer) const noexcept override;
  void destroy() noexcept override;
  int32_t enqueue(const nv::PluginTensorDesc *input_desc,
                  const nv::PluginTensorDesc *output_desc,
                  const void *const *inputs, void *const *outputs,
                  void *workspace, cudaStream_t stream) noexcept override;
  IPluginV2DynamicExt *clone() const noexcept override;
  bool supportsFormatCombination(int32_t pos,
                                 const nv::PluginTensorDesc *in_outs,
                                 int32_t nb_inputs,
                                 int32_t nb_outputs) noexcept override;
  void configurePlugin(const nv::DynamicPluginTensorDesc *in, int32_t nb_inputs,
                       const nv::DynamicPluginTensorDesc *out,
                       int32_t nb_outputs) noexcept override;
  void setPluginNamespace(const char *plugin_namespace) noexcept override;
  void attachToContext(cudnnContext *context_cudnn,
                       cublasContext *context_cublas,
                       nv::IGpuAllocator *gpu_allocator) noexcept override;
  void detachFromContext() noexcept override;

private:
  struct Params {
    int grid_x;
    int grid_y;
    int grid_z;
    float epsilon;
    int depth_distribution;
    std::array<float, 6> roi_range;
  };

  const std::string name_;
  std::string namespace_;
  Params params_{};
};

class FlashBEVPoolPluginCreator : public nv::IPluginCreator {
public:
  FlashBEVPoolPluginCreator();

  const char *getPluginName() const noexcept override;
  const char *getPluginVersion() const noexcept override;
  const nv::PluginFieldCollection *getFieldNames() noexcept override;
  const char *getPluginNamespace() const noexcept override;
  nv::IPluginV2 *
  createPlugin(const char *name,
               const nv::PluginFieldCollection *fc) noexcept override;
  nv::IPluginV2 *deserializePlugin(const char *name, const void *serial_data,
                                   size_t serial_length) noexcept override;
  void setPluginNamespace(const char *plugin_namespace) noexcept override;

private:
  static nv::PluginFieldCollection fc_;
  static std::vector<nv::PluginField> attrs_;
  std::string namespace_;
};

REGISTER_TENSORRT_PLUGIN(FlashBEVPoolPluginCreator);

#pragma GCC diagnostic pop

} // namespace flashbev::tensorrt::plugins::flash_bevpool
