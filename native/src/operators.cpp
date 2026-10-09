#include "operators.h"
#include "inferbridge/native_harness_precision.h"

#include "add_scaled_spv.h"
#include "add_spv.h"
#include "add_position_spv.h"
#include "bilinear_align_true_spv.h"
#include "bilinear_align_true_image_spv.h"
#include "bmm_spv.h"
#include "bmm_score_half_spv.h"
#include "bmm_value_half_spv.h"
#include "conv2d_spv.h"
#include "conv2d8_spv.h"
#include "conv2d_half_spv.h"
#include "conv2d8_half_spv.h"
#include "conv_transpose_nonoverlap_spv.h"
#include "conv_transpose_nonoverlap4_spv.h"
#include "conv_transpose_nonoverlap_half_spv.h"
#include "conv_transpose_nonoverlap4_half_spv.h"
#include "gelu_spv.h"
#include "layer_norm_spv.h"
#include "layer_norm_quantize_int8_spv.h"
#include "linear_spv.h"
#include "linear16_spv.h"
#include "linear_vec8_spv.h"
#include "linear_half_spv.h"
#include "linear16_half_spv.h"
#include "linear_int8_tiled_spv.h"
#include "linear_int8_tiled16_spv.h"
#include "quantize_rows_int8_spv.h"
#include "prepare_tokens_spv.h"
#include "position_bicubic_spv.h"
#include "project_tokens_spv.h"
#include "project_tokens_half_spv.h"
#include "project_tokens_accumulate_spv.h"
#include "project_tokens_half_accumulate_spv.h"
#include "relu_spv.h"
#include "softmax_lastdim_spv.h"
#include "softmax_lastdim_half_spv.h"
#include "replace_token_spv.h"
#include "qk_rope_spv.h"
#include "capture_concat_spv.h"
#include "add_uv_spv.h"
#include "exponential_spv.h"
#include "tokens_to_nchw_spv.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace da3_native {
namespace {

std::uint32_t divide_up(std::uint32_t value, std::uint32_t divisor) {
    return (value + divisor - 1) / divisor;
}

void require_bytes(
    const VulkanBuffer& buffer,
    std::uint64_t elements,
    const char* name) {
    if (elements > std::numeric_limits<std::uint64_t>::max() / sizeof(float) ||
        buffer.size() < elements * sizeof(float)) {
        throw std::invalid_argument(
            std::string(name) + " Vulkan buffer is too small");
    }
}

void require_half_elements(
    const VulkanBuffer& buffer,
    std::uint64_t elements,
    const char* name) {
    const std::uint64_t words = (elements + 1) / 2;
    if (words > std::numeric_limits<std::uint64_t>::max() /
            sizeof(std::uint32_t) ||
        buffer.size() < words * sizeof(std::uint32_t)) {
        throw std::invalid_argument(
            std::string(name) + " packed-half Vulkan buffer is too small");
    }
}

}  // namespace

VulkanOperators::VulkanOperators(VulkanContext& context)
    : context_(context),
      linear_(context.create_pipeline(
          da3_linear_spv, da3_linear_spv_size, 6, 16)),
      linear16_(context.create_pipeline(
          da3_linear16_spv, da3_linear16_spv_size, 6, 16)),
      linear_vec8_(context.create_pipeline(
          da3_linear_vec8_spv, da3_linear_vec8_spv_size, 6, 16)),
      quantize_rows_int8_(context.supports_packed_int8_dot() &&
              inferbridge::native::requested_precision() ==
                  inferbridge::native::Precision::int8
          ? context.create_pipeline(
              da3_quantize_rows_int8_spv,
                da3_quantize_rows_int8_spv_size,
              {
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            },
                            {
                                VK_ACCESS_SHADER_READ_BIT,
                                VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_SHADER_WRITE_BIT,
                            },
                            4)
          : VulkanPipeline{}),
      layer_norm_quantize_int8_(context.supports_packed_int8_dot() &&
              inferbridge::native::requested_precision() ==
                  inferbridge::native::Precision::int8
          ? context.create_pipeline(
              da3_layer_norm_quantize_int8_spv,
              da3_layer_norm_quantize_int8_spv_size, 5, 8)
          : VulkanPipeline{}),
      linear_int8_tiled_(context.supports_packed_int8_dot() &&
              inferbridge::native::requested_precision() ==
                  inferbridge::native::Precision::int8
          ? context.create_pipeline(
              da3_linear_int8_tiled_spv,
              da3_linear_int8_tiled_spv_size, 6, 28)
          : VulkanPipeline{}),
      linear_int8_tiled16_(context.supports_packed_int8_dot() &&
              inferbridge::native::requested_precision() ==
                  inferbridge::native::Precision::int8
          ? context.create_pipeline(
              da3_linear_int8_tiled16_spv,
              da3_linear_int8_tiled16_spv_size, 6, 28)
          : VulkanPipeline{}),
      linear_half_(context.create_pipeline(
          da3_linear_half_spv, da3_linear_half_spv_size, 6, 16)),
      linear16_half_(context.create_pipeline(
          da3_linear16_half_spv,
          da3_linear16_half_spv_size,
          6,
          16)),
      gelu_(context.create_pipeline(
          da3_gelu_spv, da3_gelu_spv_size, 2, 4)),
      layer_norm_(context.create_pipeline(
          da3_layer_norm_spv, da3_layer_norm_spv_size, 4, 12)),
      add_scaled_(context.create_pipeline(
          da3_add_scaled_spv, da3_add_scaled_spv_size, 4, 8)),
      bmm_(context.create_pipeline(
          da3_bmm_spv, da3_bmm_spv_size, 3, 44)),
      bmm_score_half_(context.create_pipeline(
          da3_bmm_score_half_spv,
          da3_bmm_score_half_spv_size,
          2,
          8)),
      bmm_value_half_(context.create_pipeline(
          da3_bmm_value_half_spv,
          da3_bmm_value_half_spv_size,
          3,
          8)),
      softmax_lastdim_(context.create_pipeline(
          da3_softmax_lastdim_spv,
          da3_softmax_lastdim_spv_size,
          2,
          8)),
      softmax_lastdim_half_(context.create_pipeline(
          da3_softmax_lastdim_half_spv,
          da3_softmax_lastdim_half_spv_size,
          {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
          {
              VK_ACCESS_SHADER_READ_BIT |
              VK_ACCESS_SHADER_WRITE_BIT,
          },
          8)),
      prepare_tokens_(context.create_pipeline(
          da3_prepare_tokens_spv,
          da3_prepare_tokens_spv_size,
          5,
          24)),
      position_bicubic_(context.create_pipeline(
          da3_position_bicubic_spv,
          da3_position_bicubic_spv_size,
          {
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          },
          0)),
      add_position_(context.create_pipeline(
          da3_add_position_spv,
          da3_add_position_spv_size,
          4,
          20)),
      add_(context.create_pipeline(
          da3_add_spv, da3_add_spv_size, 3, 4)),
      project_tokens_(context.create_pipeline(
          da3_project_tokens_spv,
          da3_project_tokens_spv_size,
          4,
          20)),
      project_tokens_half_(context.create_pipeline(
          da3_project_tokens_half_spv,
          da3_project_tokens_half_spv_size,
          4,
          20)),
      project_tokens_accumulate_(context.create_pipeline(
          da3_project_tokens_accumulate_spv,
          da3_project_tokens_accumulate_spv_size,
          5,
          20)),
      project_tokens_half_accumulate_(context.create_pipeline(
          da3_project_tokens_half_accumulate_spv,
          da3_project_tokens_half_accumulate_spv_size,
          5,
          20)),
      conv2d_(context.create_pipeline(
          da3_conv2d_spv, da3_conv2d_spv_size, 4, 48)),
      conv2d8_(context.create_pipeline(
          da3_conv2d8_spv, da3_conv2d8_spv_size, 4, 48)),
      conv2d_half_(context.create_pipeline(
          da3_conv2d_half_spv, da3_conv2d_half_spv_size, 4, 48)),
      conv2d8_half_(context.create_pipeline(
          da3_conv2d8_half_spv,
          da3_conv2d8_half_spv_size,
          4,
          48)),
      conv_transpose_nonoverlap_(context.create_pipeline(
          da3_conv_transpose_nonoverlap_spv,
          da3_conv_transpose_nonoverlap_spv_size,
          4,
          24)),
      conv_transpose_nonoverlap4_(context.create_pipeline(
          da3_conv_transpose_nonoverlap4_spv,
          da3_conv_transpose_nonoverlap4_spv_size,
          4,
          24)),
      conv_transpose_nonoverlap_half_(context.create_pipeline(
          da3_conv_transpose_nonoverlap_half_spv,
          da3_conv_transpose_nonoverlap_half_spv_size,
          4,
          24)),
      conv_transpose_nonoverlap4_half_(context.create_pipeline(
          da3_conv_transpose_nonoverlap4_half_spv,
          da3_conv_transpose_nonoverlap4_half_spv_size,
          4,
          24)),
      bilinear_align_true_(context.create_pipeline(
          da3_bilinear_align_true_spv,
          da3_bilinear_align_true_spv_size,
          2,
          24)),
      bilinear_align_true_image_(context.create_pipeline(
          da3_bilinear_align_true_image_spv,
          da3_bilinear_align_true_image_spv_size,
          {
              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
              VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          },
          16)),
      relu_(context.create_pipeline(
          da3_relu_spv, da3_relu_spv_size, 2, 4)),
      replace_token_(context.create_pipeline(
          da3_replace_token_spv, da3_replace_token_spv_size, 2, 4)),
      qk_rope_(context.create_pipeline(
          da3_qk_rope_spv, da3_qk_rope_spv_size, 5, 16)),
      capture_concat_(context.create_pipeline(
          da3_capture_concat_spv, da3_capture_concat_spv_size, 3, 8)),
      add_uv_(context.create_pipeline(
          da3_add_uv_spv, da3_add_uv_spv_size, 1, 20)),
      exponential_(context.create_pipeline(
          da3_exponential_spv, da3_exponential_spv_size, 1, 4)),
      tokens_to_nchw_(context.create_pipeline(
          da3_tokens_to_nchw_spv, da3_tokens_to_nchw_spv_size, 2, 8)) {
    linear_.set_debug_name("linear");
    linear16_.set_debug_name("linear16");
    linear_vec8_.set_debug_name("linear_vec8");
    if (context.supports_packed_int8_dot()) {
        quantize_rows_int8_.set_debug_name("quantize_rows_int8");
        linear_int8_tiled_.set_debug_name("linear_int8_tiled");
        linear_int8_tiled16_.set_debug_name("linear_int8_tiled16");
    }
    linear_half_.set_debug_name("linear_half");
    linear16_half_.set_debug_name("linear16_half");
    gelu_.set_debug_name("gelu");
    layer_norm_.set_debug_name("layer_norm");
    add_scaled_.set_debug_name("add_scaled");
    bmm_.set_debug_name("bmm");
    bmm_score_half_.set_debug_name("bmm_score_half");
    bmm_value_half_.set_debug_name("bmm_value_half");
    softmax_lastdim_.set_debug_name("softmax_lastdim");
    softmax_lastdim_half_.set_debug_name(
        "softmax_lastdim_half");
    prepare_tokens_.set_debug_name("prepare_tokens");
    position_bicubic_.set_debug_name("position_bicubic");
    add_position_.set_debug_name("add_position");
    add_.set_debug_name("add");
    project_tokens_.set_debug_name("project_tokens");
    project_tokens_half_.set_debug_name(
        "project_tokens_half");
    project_tokens_accumulate_.set_debug_name(
        "project_tokens_accumulate");
    project_tokens_half_accumulate_.set_debug_name(
        "project_tokens_half_accumulate");
    conv2d_.set_debug_name("conv2d");
    conv2d8_.set_debug_name("conv2d8");
    conv2d_half_.set_debug_name("conv2d_half");
    conv2d8_half_.set_debug_name("conv2d8_half");
    conv_transpose_nonoverlap_.set_debug_name(
        "conv_transpose_nonoverlap");
    conv_transpose_nonoverlap4_.set_debug_name(
        "conv_transpose_nonoverlap4");
    conv_transpose_nonoverlap_half_.set_debug_name(
        "conv_transpose_nonoverlap_half");
    conv_transpose_nonoverlap4_half_.set_debug_name(
        "conv_transpose_nonoverlap4_half");
    bilinear_align_true_.set_debug_name(
        "bilinear_align_true");
    bilinear_align_true_image_.set_debug_name(
        "bilinear_align_true_image");
    relu_.set_debug_name("relu");
    replace_token_.set_debug_name("replace_token");
    qk_rope_.set_debug_name("qk_rope");
    capture_concat_.set_debug_name("capture_concat");
    add_uv_.set_debug_name("add_uv");
    exponential_.set_debug_name("exponential");
    tokens_to_nchw_.set_debug_name("tokens_to_nchw");
}

#include <inferbridge/vulkan/operators/vulkan_operators_linear_int8_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_layer_norm_linear_int8.h>

#include <inferbridge/vulkan/operators/vulkan_operators_linear_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_layer_norm_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add_scaled.h>

#include <inferbridge/vulkan/operators/vulkan_operators_attention_head64_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_prepare_tokens_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_project_tokens_variant_2.h>

#include <inferbridge/vulkan/operators/vulkan_operators_conv2d_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_conv_transpose_nonoverlap_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_bilinear_align_true_variant_1.h>

#include <inferbridge/vulkan/operators/vulkan_operators_bilinear_align_true_image.h>

#include <inferbridge/vulkan/operators/vulkan_operators_relu.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add.h>

#include <inferbridge/vulkan/operators/vulkan_operators_replace_token.h>

#include <inferbridge/vulkan/operators/vulkan_operators_qk_norm_rope.h>

#include <inferbridge/vulkan/operators/vulkan_operators_capture_concat.h>

#include <inferbridge/vulkan/operators/vulkan_operators_add_uv.h>

#include <inferbridge/vulkan/operators/vulkan_operators_exponential.h>

#include <inferbridge/vulkan/operators/vulkan_operators_tokens_to_nchw.h>

}  // namespace da3_native
