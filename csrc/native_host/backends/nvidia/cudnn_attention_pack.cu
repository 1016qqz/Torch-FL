// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "cudnn_attention_pack.h"

#include <ATen/ops/empty.h>
#include <c10/core/DeviceGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <flagos.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace flagos::nvidia {
namespace {

template <typename T>
__device__ __forceinline__ float ToFloat(T x) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __bfloat162float(x);
  } else if constexpr (std::is_same_v<T, __half>) {
    return __half2float(x);
  } else {
    return static_cast<float>(x);
  }
}

template <typename OutT>
__global__ void BoolMaskToPaddedBiasKernel(
    const bool* __restrict__ mask,
    OutT* __restrict__ out,
    int64_t b0, int64_t b1,
    int64_t m_sq, int64_t m_sk,
    int64_t sq, int64_t sk,
    int64_t sq_pad, int64_t sk_pad) {
  const int64_t total = b0 * b1 * sq_pad * sk_pad;
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  const float neg_inf = -INFINITY;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += step) {
    const int64_t j = idx % sk_pad;
    int64_t rem = idx / sk_pad;
    const int64_t i = rem % sq_pad;
    rem /= sq_pad;
    const int64_t h = rem % b1;
    const int64_t b = rem / b1;

    float v = neg_inf;
    if (i < sq && j < sk) {
      const int64_t mi = (m_sq == 1) ? 0 : i;
      const int64_t mj = (m_sk == 1) ? 0 : j;
      const bool keep = mask[((b * b1 + h) * m_sq + mi) * m_sk + mj];
      v = keep ? 0.0f : neg_inf;
    } else if (i >= sq && j == 0) {
      v = 0.0f;
    }
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
      out[idx] = __float2bfloat16(v);
    } else if constexpr (std::is_same_v<OutT, __half>) {
      out[idx] = __float2half(v);
    } else {
      out[idx] = static_cast<OutT>(v);
    }
  }
}

template <typename SrcT, typename OutT>
__global__ void FloatMaskToPaddedBiasKernel(
    const SrcT* __restrict__ mask,
    OutT* __restrict__ out,
    int64_t b0, int64_t b1,
    int64_t m_sq, int64_t m_sk,
    int64_t sq, int64_t sk,
    int64_t sq_pad, int64_t sk_pad) {
  const int64_t total = b0 * b1 * sq_pad * sk_pad;
  const int64_t step = int64_t(blockDim.x) * gridDim.x;
  const float neg_inf = -INFINITY;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += step) {
    const int64_t j = idx % sk_pad;
    int64_t rem = idx / sk_pad;
    const int64_t i = rem % sq_pad;
    rem /= sq_pad;
    const int64_t h = rem % b1;
    const int64_t b = rem / b1;

    float v = neg_inf;
    if (i < sq && j < sk) {
      const int64_t mi = (m_sq == 1) ? 0 : i;
      const int64_t mj = (m_sk == 1) ? 0 : j;
      v = ToFloat(mask[((b * b1 + h) * m_sq + mi) * m_sk + mj]);
    } else if (i >= sq && j == 0) {
      v = 0.0f;
    }
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
      out[idx] = __float2bfloat16(v);
    } else if constexpr (std::is_same_v<OutT, __half>) {
      out[idx] = __float2half(v);
    } else {
      out[idx] = static_cast<OutT>(v);
    }
  }
}

}  // namespace

at::Tensor TryBuildPaddedBias(
    const at::Tensor& mask_4d,
    at::ScalarType out_dtype,
    int64_t sq, int64_t sk,
    int64_t sq_pad, int64_t sk_pad) {
  if (!mask_4d.defined() || !mask_4d.device().is_privateuseone() || mask_4d.dim() != 4) {
    return {};
  }
  if (out_dtype != at::kBFloat16 && out_dtype != at::kHalf && out_dtype != at::kFloat) {
    return {};
  }
  const int64_t b0 = mask_4d.size(0), b1 = mask_4d.size(1);
  const int64_t m_sq = mask_4d.size(2), m_sk = mask_4d.size(3);
  if ((m_sq != 1 && m_sq != sq) || (m_sk != 1 && m_sk != sk)) return {};

  const c10::OptionalDeviceGuard guard(mask_4d.device());
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(mask_4d.device().index()));
  auto m = mask_4d.is_contiguous() ? mask_4d : mask_4d.contiguous();
  auto out = at::empty({b0, b1, sq_pad, sk_pad}, mask_4d.options().dtype(out_dtype));
  const int64_t total = out.numel();
  if (total == 0) return out;

  constexpr int threads = 256;
  const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
  if (m.scalar_type() == at::kBool) {
    if (out_dtype == at::kBFloat16) {
      BoolMaskToPaddedBiasKernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
          static_cast<const bool*>(m.const_data_ptr()),
          static_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
          b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
    } else if (out_dtype == at::kHalf) {
      BoolMaskToPaddedBiasKernel<__half><<<blocks, threads, 0, stream>>>(
          static_cast<const bool*>(m.const_data_ptr()),
          static_cast<__half*>(out.mutable_data_ptr()),
          b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
    } else {
      BoolMaskToPaddedBiasKernel<float><<<blocks, threads, 0, stream>>>(
          static_cast<const bool*>(m.const_data_ptr()),
          static_cast<float*>(out.mutable_data_ptr()),
          b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
    }
  } else if (m.scalar_type() == at::kBFloat16 && out_dtype == at::kBFloat16) {
    FloatMaskToPaddedBiasKernel<__nv_bfloat16, __nv_bfloat16><<<blocks, threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(m.const_data_ptr()),
        static_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
        b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
  } else if (m.scalar_type() == at::kFloat && out_dtype == at::kBFloat16) {
    FloatMaskToPaddedBiasKernel<float, __nv_bfloat16><<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(m.const_data_ptr()),
        static_cast<__nv_bfloat16*>(out.mutable_data_ptr()),
        b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
  } else if (m.scalar_type() == at::kHalf && out_dtype == at::kHalf) {
    FloatMaskToPaddedBiasKernel<__half, __half><<<blocks, threads, 0, stream>>>(
        static_cast<const __half*>(m.const_data_ptr()),
        static_cast<__half*>(out.mutable_data_ptr()),
        b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
  } else if (m.scalar_type() == at::kFloat && out_dtype == at::kHalf) {
    FloatMaskToPaddedBiasKernel<float, __half><<<blocks, threads, 0, stream>>>(
        static_cast<const float*>(m.const_data_ptr()),
        static_cast<__half*>(out.mutable_data_ptr()),
        b0, b1, m_sq, m_sk, sq, sk, sq_pad, sk_pad);
  } else {
    return {};
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryBuildPaddedBias failed: ", cudaGetErrorString(err));
  return out;
}


template <typename T>
__global__ void PadSeqDim4DKernel(
    const T* __restrict__ src,
    T* __restrict__ dst,
    int64_t bh,
    int64_t s_src,
    int64_t s_dst,
    int64_t d,
    int64_t s_stride_bh,
    int64_t s_stride_s,
    int64_t s_stride_d) {
  const int64_t total = bh * s_dst * d;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t sd = s_dst * d;
  for (int64_t idx = idx0; idx < total; idx += step) {
    const int64_t bh_i = idx / sd;
    const int64_t rem = idx - bh_i * sd;
    const int64_t s_i = rem / d;
    const int64_t d_i = rem - s_i * d;
    if (s_i < s_src) {
      dst[idx] = src[bh_i * s_stride_bh + s_i * s_stride_s + d_i * s_stride_d];
    } else {
      dst[idx] = T{};
    }
  }
}

__global__ void PadSeqDim4DVec16Kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int64_t bh,
    int64_t s_src,
    int64_t s_dst,
    int64_t d_vec,
    int64_t s_stride_bh_vec,
    int64_t s_stride_s_vec) {
  const int64_t total = bh * s_dst * d_vec;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t sd = s_dst * d_vec;
  const uint4 zero_v{0u, 0u, 0u, 0u};
  for (int64_t idx = idx0; idx < total; idx += step) {
    const int64_t bh_i = idx / sd;
    const int64_t rem = idx - bh_i * sd;
    const int64_t s_i = rem / d_vec;
    const int64_t dv_i = rem - s_i * d_vec;
    if (s_i < s_src) {
      dst[idx] = src[bh_i * s_stride_bh_vec + s_i * s_stride_s_vec + dv_i];
    } else {
      dst[idx] = zero_v;
    }
  }
}

at::Tensor TryPadSeqDim(const at::Tensor& x, int64_t target_s) {
  if (!x.defined() || x.dim() != 4 || !x.device().is_privateuseone() ||
      x.layout() != at::kStrided || x.is_neg() || x.has_names()) {
    return {};
  }
  const int64_t b = x.size(0), h = x.size(1), s_src = x.size(2), d = x.size(3);
  if (s_src == target_s) {
    return x.is_contiguous() ? x : x.contiguous();
  }
  if (target_s < s_src) return {};
  const auto dt = x.scalar_type();
  if (dt != at::kBFloat16 && dt != at::kHalf && dt != at::kFloat) return {};
  const c10::OptionalDeviceGuard guard(x.device());
  auto out = at::empty({b, h, target_s, d}, x.options());
  const int64_t total = out.numel();
  if (total == 0) return out;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x.device().index()));
  // Ensure [B, H] dimensions are collapsible into BH (contiguous across B and H, or make contiguous if B stride != H*h_stride)
  at::Tensor src = x;
  if (b > 1 && src.stride(0) != h * src.stride(1)) {
    src = x.contiguous();
  }
  const int64_t bh = b * h;
  const int64_t es = src.element_size();
  const int64_t st_bh = (h > 1) ? src.stride(1) : src.stride(0);
  const int64_t st_s = src.stride(2);
  const int64_t st_d = src.stride(3);
  constexpr int threads = 256;
  // Fast 16-byte vectorized path when D is contiguous and 16-byte aligned.
  const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src.const_data_ptr());
  const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  if (st_d == 1 && ((d * es) % 16 == 0) && ((st_s * es) % 16 == 0) &&
      ((st_bh * es) % 16 == 0) && (src_addr % 16 == 0) && (dst_addr % 16 == 0)) {
    const int64_t elems_per_vec = 16 / es;
    const int64_t d_vec = d / elems_per_vec;
    const int64_t total_vec = bh * target_s * d_vec;
    const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
    PadSeqDim4DVec16Kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src.const_data_ptr()),
        reinterpret_cast<uint4*>(out.mutable_data_ptr()),
        bh, s_src, target_s, d_vec, st_bh / elems_per_vec, st_s / elems_per_vec);
  } else {
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
    if (dt == at::kBFloat16) {
      PadSeqDim4DKernel<uint16_t><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(src.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          bh, s_src, target_s, d, st_bh, st_s, st_d);
    } else if (dt == at::kHalf) {
      PadSeqDim4DKernel<uint16_t><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(src.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          bh, s_src, target_s, d, st_bh, st_s, st_d);
    } else {
      PadSeqDim4DKernel<uint32_t><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint32_t*>(src.const_data_ptr()),
          reinterpret_cast<uint32_t*>(out.mutable_data_ptr()),
          bh, s_src, target_s, d, st_bh, st_s, st_d);
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryPadSeqDim failed: ", cudaGetErrorString(err));
  return out;
}

namespace {

template <typename ElemT>
__global__ void ShiftPadSeq4DKernel(
    const ElemT* __restrict__ src,
    ElemT* __restrict__ dst,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ lens,
    int64_t b_sz, int64_t h_sz, int64_t s_src, int64_t s_dst, int64_t d_sz,
    int64_t st_b, int64_t st_h, int64_t st_s) {
  const int64_t total = b_sz * h_sz * s_dst * d_sz;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t sd = s_dst * d_sz;
  const int64_t hsd = h_sz * sd;
  const ElemT zero_v{};
  for (int64_t idx = idx0; idx < total; idx += step) {
    const int64_t b = idx / hsd;
    int64_t rem = idx - b * hsd;
    const int64_t h = rem / sd;
    rem -= h * sd;
    const int64_t s = rem / d_sz;
    const int64_t d = rem - s * d_sz;
    const int64_t len_b = lens ? static_cast<int64_t>(lens[b]) : s_src;
    const int64_t off_b = offsets ? static_cast<int64_t>(offsets[b]) : 0;
    if (s < len_b && (off_b + s) < s_src) {
      dst[idx] = src[b * st_b + h * st_h + (off_b + s) * st_s + d];
    } else {
      dst[idx] = zero_v;
    }
  }
}

template <typename ElemT, bool TransposeBshd>
__global__ void UnshiftSeq4DKernel(
    const ElemT* __restrict__ src,
    ElemT* __restrict__ dst,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ lens,
    int64_t b_sz, int64_t h_sz, int64_t s_pad, int64_t s_orig, int64_t d_sz) {
  const int64_t total = b_sz * h_sz * s_orig * d_sz;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const ElemT zero_v{};
  for (int64_t idx = idx0; idx < total; idx += step) {
    int64_t b, h, s_orig_i, d;
    if constexpr (TransposeBshd) {
      // dst is [B, S_orig, H, D]
      const int64_t hd = h_sz * d_sz;
      const int64_t shd = s_orig * hd;
      b = idx / shd;
      int64_t rem = idx - b * shd;
      s_orig_i = rem / hd;
      rem -= s_orig_i * hd;
      h = rem / d_sz;
      d = rem - h * d_sz;
    } else {
      // dst is [B, H, S_orig, D]
      const int64_t sd = s_orig * d_sz;
      const int64_t hsd = h_sz * sd;
      b = idx / hsd;
      int64_t rem = idx - b * hsd;
      h = rem / sd;
      rem -= h * sd;
      s_orig_i = rem / d_sz;
      d = rem - s_orig_i * d_sz;
    }
    const int64_t off_b = offsets ? static_cast<int64_t>(offsets[b]) : 0;
    const int64_t len_b = lens ? static_cast<int64_t>(lens[b]) : s_orig;
    const int64_t s_rel = s_orig_i - off_b;
    if (s_rel >= 0 && s_rel < len_b && s_rel < s_pad) {
      dst[idx] = src[((b * h_sz + h) * s_pad + s_rel) * d_sz + d];
    } else {
      dst[idx] = zero_v;
    }
  }
}

template <typename ElemT>
__global__ void PackVarlenSeqKernel(
    const ElemT* __restrict__ src,
    ElemT* __restrict__ dst,
    const int32_t* __restrict__ cu_seqlens,
    int64_t b_real, int64_t b_pad, int64_t h_sz, int64_t s_dst, int64_t d_sz,
    int64_t st_h, int64_t st_s) {
  const int64_t total = b_pad * h_sz * s_dst * d_sz;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t sd = s_dst * d_sz;
  const int64_t hsd = h_sz * sd;
  const ElemT zero_v{};
  for (int64_t idx = idx0; idx < total; idx += step) {
    const int64_t b = idx / hsd;
    if (b >= b_real) {
      dst[idx] = zero_v;
      continue;
    }
    int64_t rem = idx - b * hsd;
    const int64_t h = rem / sd;
    rem -= h * sd;
    const int64_t s = rem / d_sz;
    const int64_t d = rem - s * d_sz;
    const int64_t start = static_cast<int64_t>(cu_seqlens[b]);
    const int64_t len = static_cast<int64_t>(cu_seqlens[b + 1]) - start;
    if (s < len) {
      dst[idx] = src[h * st_h + (start + s) * st_s + d];
    } else {
      dst[idx] = zero_v;
    }
  }
}

template <typename ElemT, bool TransposeBshd>
__global__ void UnpackVarlenSeqKernel(
    const ElemT* __restrict__ src,
    ElemT* __restrict__ dst,
    const int32_t* __restrict__ cu_seqlens,
    int64_t b_sz, int64_t h_sz, int64_t s_pad, int64_t total_s, int64_t d_sz) {
  const int64_t total = b_sz * h_sz * s_pad * d_sz;
  const int64_t idx0 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int64_t sd = s_pad * d_sz;
  const int64_t hsd = h_sz * sd;
  for (int64_t idx = idx0; idx < total; idx += step) {
    const int64_t b = idx / hsd;
    int64_t rem = idx - b * hsd;
    const int64_t h = rem / sd;
    rem -= h * sd;
    const int64_t s = rem / d_sz;
    const int64_t d = rem - s * d_sz;
    const int64_t start = static_cast<int64_t>(cu_seqlens[b]);
    const int64_t len = static_cast<int64_t>(cu_seqlens[b + 1]) - start;
    if (s < len) {
      if constexpr (TransposeBshd) {
        dst[((start + s) * h_sz + h) * d_sz + d] = src[idx];
      } else {
        dst[(h * total_s + (start + s)) * d_sz + d] = src[idx];
      }
    }
  }
}

}  // namespace

at::Tensor TryShiftPadSeqDim(const at::Tensor& x, const at::Tensor& offsets,
                             const at::Tensor& lens, int64_t target_s) {
  TORCH_CHECK(x.defined() && x.dim() == 4 && x.device().is_privateuseone(),
              "TryShiftPadSeqDim expects 4D FlagOS tensor");
  const auto dt = x.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf, "TryShiftPadSeqDim supports BF16/FP16");
  const int64_t b = x.size(0), h = x.size(1), s_src = x.size(2), d = x.size(3);
  at::Tensor src = (x.stride(3) == 1) ? x : x.contiguous();
  const c10::OptionalDeviceGuard guard(src.device());
  auto out = at::empty({b, h, target_s, d}, src.options());
  if (out.numel() == 0) return out;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(src.device().index()));
  const int32_t* off_ptr = offsets.defined() ? offsets.const_data_ptr<int32_t>() : nullptr;
  const int32_t* len_ptr = lens.defined() ? lens.const_data_ptr<int32_t>() : nullptr;
  const int64_t st_b = src.stride(0), st_h = src.stride(1), st_s = src.stride(2);
  constexpr int threads = 256;
  const uintptr_t sa = reinterpret_cast<uintptr_t>(src.const_data_ptr());
  const uintptr_t da = reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  if ((d % 8 == 0) && (st_b % 8 == 0) && (st_h % 8 == 0) && (st_s % 8 == 0) &&
      (sa % 16 == 0) && (da % 16 == 0)) {
    const int64_t d_vec = d / 8;
    const int64_t total_vec = b * h * target_s * d_vec;
    const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
    ShiftPadSeq4DKernel<uint4><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src.const_data_ptr()),
        reinterpret_cast<uint4*>(out.mutable_data_ptr()),
        off_ptr, len_ptr, b, h, s_src, target_s, d_vec, st_b / 8, st_h / 8, st_s / 8);
  } else {
    const int64_t total = out.numel();
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
    ShiftPadSeq4DKernel<uint16_t><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(src.const_data_ptr()),
        reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
        off_ptr, len_ptr, b, h, s_src, target_s, d, st_b, st_h, st_s);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryShiftPadSeqDim failed: ", cudaGetErrorString(err));
  return out;
}

at::Tensor TryUnshiftSeqDim(const at::Tensor& x_pad, const at::Tensor& offsets,
                            const at::Tensor& lens, int64_t orig_s, bool transpose_bshd) {
  TORCH_CHECK(x_pad.defined() && x_pad.dim() == 4 && x_pad.is_contiguous() && x_pad.device().is_privateuseone(),
              "TryUnshiftSeqDim expects contiguous 4D FlagOS tensor");
  const auto dt = x_pad.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf, "TryUnshiftSeqDim supports BF16/FP16");
  const int64_t b = x_pad.size(0), h = x_pad.size(1), s_pad = x_pad.size(2), d = x_pad.size(3);
  const c10::OptionalDeviceGuard guard(x_pad.device());
  auto out = transpose_bshd
      ? at::empty({b, orig_s, h, d}, x_pad.options())
      : at::empty({b, h, orig_s, d}, x_pad.options());
  if (out.numel() == 0) return out;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x_pad.device().index()));
  const int32_t* off_ptr = offsets.defined() ? offsets.const_data_ptr<int32_t>() : nullptr;
  const int32_t* len_ptr = lens.defined() ? lens.const_data_ptr<int32_t>() : nullptr;
  constexpr int threads = 256;
  const uintptr_t sa = reinterpret_cast<uintptr_t>(x_pad.const_data_ptr());
  const uintptr_t da = reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  if ((d % 8 == 0) && (sa % 16 == 0) && (da % 16 == 0)) {
    const int64_t d_vec = d / 8;
    const int64_t total_vec = b * h * orig_s * d_vec;
    const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
    if (transpose_bshd) {
      UnshiftSeq4DKernel<uint4, true><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint4*>(out.mutable_data_ptr()),
          off_ptr, len_ptr, b, h, s_pad, orig_s, d_vec);
    } else {
      UnshiftSeq4DKernel<uint4, false><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint4*>(out.mutable_data_ptr()),
          off_ptr, len_ptr, b, h, s_pad, orig_s, d_vec);
    }
  } else {
    const int64_t total = out.numel();
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
    if (transpose_bshd) {
      UnshiftSeq4DKernel<uint16_t, true><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          off_ptr, len_ptr, b, h, s_pad, orig_s, d);
    } else {
      UnshiftSeq4DKernel<uint16_t, false><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          off_ptr, len_ptr, b, h, s_pad, orig_s, d);
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryUnshiftSeqDim failed: ", cudaGetErrorString(err));
  return out;
}

at::Tensor TryPackVarlenSeq(const at::Tensor& x, const at::Tensor& cu_seqlens,
                            int64_t b_pad, int64_t target_s) {
  TORCH_CHECK(x.defined() && x.dim() == 4 && x.size(0) == 1 && x.device().is_privateuseone(),
              "TryPackVarlenSeq expects [1, H, total_s, D] FlagOS tensor");
  const auto dt = x.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf, "TryPackVarlenSeq supports BF16/FP16");
  const int64_t b_real = cu_seqlens.numel() - 1;
  TORCH_CHECK(b_pad >= b_real, "TryPackVarlenSeq: b_pad < b_real");
  const int64_t h = x.size(1), d = x.size(3);
  at::Tensor src = (x.stride(3) == 1) ? x : x.contiguous();
  at::Tensor cu = cu_seqlens.is_contiguous() ? cu_seqlens : cu_seqlens.contiguous();
  const c10::OptionalDeviceGuard guard(src.device());
  auto out = at::empty({b_pad, h, target_s, d}, src.options());
  if (out.numel() == 0) return out;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(src.device().index()));
  const int64_t st_h = src.stride(1), st_s = src.stride(2);
  constexpr int threads = 256;
  const uintptr_t sa = reinterpret_cast<uintptr_t>(src.const_data_ptr());
  const uintptr_t da = reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  if ((d % 8 == 0) && (st_h % 8 == 0) && (st_s % 8 == 0) && (sa % 16 == 0) && (da % 16 == 0)) {
    const int64_t d_vec = d / 8;
    const int64_t total_vec = b_pad * h * target_s * d_vec;
    const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
    PackVarlenSeqKernel<uint4><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(src.const_data_ptr()),
        reinterpret_cast<uint4*>(out.mutable_data_ptr()),
        cu.const_data_ptr<int32_t>(), b_real, b_pad, h, target_s, d_vec, st_h / 8, st_s / 8);
  } else {
    const int64_t total = out.numel();
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
    PackVarlenSeqKernel<uint16_t><<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(src.const_data_ptr()),
        reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
        cu.const_data_ptr<int32_t>(), b_real, b_pad, h, target_s, d, st_h, st_s);
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryPackVarlenSeq failed: ", cudaGetErrorString(err));
  return out;
}

at::Tensor TryUnpackVarlenSeq(const at::Tensor& x_pad, const at::Tensor& cu_seqlens,
                              int64_t total_s, bool transpose_bshd) {
  TORCH_CHECK(x_pad.defined() && x_pad.dim() == 4 && x_pad.is_contiguous() && x_pad.device().is_privateuseone(),
              "TryUnpackVarlenSeq expects contiguous 4D FlagOS tensor");
  const auto dt = x_pad.scalar_type();
  TORCH_CHECK(dt == at::kBFloat16 || dt == at::kHalf, "TryUnpackVarlenSeq supports BF16/FP16");
  const int64_t b = cu_seqlens.numel() - 1;
  TORCH_CHECK(b <= x_pad.size(0), "TryUnpackVarlenSeq: b > x_pad.size(0)");
  const int64_t h = x_pad.size(1), s_pad = x_pad.size(2), d = x_pad.size(3);
  at::Tensor cu = cu_seqlens.is_contiguous() ? cu_seqlens : cu_seqlens.contiguous();
  const c10::OptionalDeviceGuard guard(x_pad.device());
  auto out = transpose_bshd
      ? at::empty({1, total_s, h, d}, x_pad.options())
      : at::empty({1, h, total_s, d}, x_pad.options());
  if (out.numel() == 0) return out;
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(x_pad.device().index()));
  constexpr int threads = 256;
  const uintptr_t sa = reinterpret_cast<uintptr_t>(x_pad.const_data_ptr());
  const uintptr_t da = reinterpret_cast<uintptr_t>(out.mutable_data_ptr());
  if ((d % 8 == 0) && (sa % 16 == 0) && (da % 16 == 0)) {
    const int64_t d_vec = d / 8;
    const int64_t total_vec = b * h * s_pad * d_vec;
    const int blocks = static_cast<int>(std::min<int64_t>((total_vec + threads - 1) / threads, 65535));
    if (transpose_bshd) {
      UnpackVarlenSeqKernel<uint4, true><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint4*>(out.mutable_data_ptr()),
          cu.const_data_ptr<int32_t>(), b, h, s_pad, total_s, d_vec);
    } else {
      UnpackVarlenSeqKernel<uint4, false><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint4*>(out.mutable_data_ptr()),
          cu.const_data_ptr<int32_t>(), b, h, s_pad, total_s, d_vec);
    }
  } else {
    const int64_t total = b * h * s_pad * d;
    const int blocks = static_cast<int>(std::min<int64_t>((total + threads - 1) / threads, 65535));
    if (transpose_bshd) {
      UnpackVarlenSeqKernel<uint16_t, true><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          cu.const_data_ptr<int32_t>(), b, h, s_pad, total_s, d);
    } else {
      UnpackVarlenSeqKernel<uint16_t, false><<<blocks, threads, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(x_pad.const_data_ptr()),
          reinterpret_cast<uint16_t*>(out.mutable_data_ptr()),
          cu.const_data_ptr<int32_t>(), b, h, s_pad, total_s, d);
    }
  }
  auto err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "NVIDIA TryUnpackVarlenSeq failed: ", cudaGetErrorString(err));
  return out;
}

}  // namespace flagos::nvidia
