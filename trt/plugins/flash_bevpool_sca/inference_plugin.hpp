// Copyright 2026 Shunsuke Yokokawa
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <NvInfer.h>
#include <NvInferRuntime.h>

#include <array>
#include <string>
#include <vector>

namespace flashbev::tensorrt::plugins::flash_bevpool_sca {

namespace nv = nvinfer1;

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

// Maximum supported pyramid levels (compile-time bound; bumps the size of
// `Params` if increased). 8 covers any realistic FPN.
constexpr int kMaxLevels = 8;

class FlashBEVPoolSCAPlugin final : public nv::IPluginV2DynamicExt {
  using nv::IPluginV2Ext::configurePlugin;
  using nv::IPluginV2Ext::enqueue;
  using nv::IPluginV2Ext::getOutputDimensions;
  using nv::IPluginV2Ext::getWorkspaceSize;

public:
  FlashBEVPoolSCAPlugin() = delete;
  FlashBEVPoolSCAPlugin(const std::string &name, int grid_x, int grid_y, int grid_z,
                        std::array<float, 6> roi_range, int image_h, int image_w,
                        int num_heads, int num_levels,
                        const std::vector<int> &spatial_shapes,
                        const std::vector<int> &level_start_index,
                        float epsilon);
  FlashBEVPoolSCAPlugin(const std::string &name, const void *buffer, size_t length);
  ~FlashBEVPoolSCAPlugin() override;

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
    int image_h;
    int image_w;
    int num_heads;
    int num_levels;
    float epsilon;
    std::array<float, 6> roi_range;
    // Padded fixed-size storage so the params struct is POD-serializable.
    std::array<int, kMaxLevels * 2> spatial_shapes;
    std::array<int, kMaxLevels> level_start_index;
  };

  const std::string name_;
  std::string namespace_;
  Params params_{};
  // Device-side copies populated in initialize().
  int *spatial_shapes_dev_ = nullptr;
  int *level_start_index_dev_ = nullptr;
};

class FlashBEVPoolSCAPluginCreator : public nv::IPluginCreator {
public:
  FlashBEVPoolSCAPluginCreator();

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

REGISTER_TENSORRT_PLUGIN(FlashBEVPoolSCAPluginCreator);

#pragma GCC diagnostic pop

} // namespace flashbev::tensorrt::plugins::flash_bevpool_sca
