// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ATen/ATen.h>
#include <cstdint>

namespace flagos::nvidia {

// Convert 4D bool/float attention mask to padded additive bias matching bucketed
// [B, H, sq_pad, sk_pad] cuDNN SDPA layout.
at::Tensor TryBuildPaddedBias(
    const at::Tensor& mask_4d, at::ScalarType out_dtype,
    int64_t sq, int64_t sk, int64_t sq_pad, int64_t sk_pad);

// Zero-pad sequence dimension (dim 2) of a 4D [B, H, S, D] tensor to target_s.
at::Tensor TryPadSeqDim(const at::Tensor& x, int64_t target_s);

// Fused left-pad shift + bucket pad: [B, H, S_src, D] -> contiguous [B, H, target_s, D].
at::Tensor TryShiftPadSeqDim(const at::Tensor& x, const at::Tensor& offsets,
                             const at::Tensor& lens, int64_t target_s);

// Fused unshift + zero-pad + optional BSHD transpose:
// [B, H, S_pad, D] -> [B, orig_s, H, D] or [B, H, orig_s, D].
at::Tensor TryUnshiftSeqDim(const at::Tensor& x_pad, const at::Tensor& offsets,
                            const at::Tensor& lens, int64_t orig_s, bool transpose_bshd);

// Pack ragged [1, H, total_s, D] using cu_seqlens [B+1] int32 -> contiguous [b_pad, H, target_s, D].
at::Tensor TryPackVarlenSeq(const at::Tensor& x, const at::Tensor& cu_seqlens,
                            int64_t b_pad, int64_t target_s);

// Unpack [B, H, S_pad, D] using cu_seqlens [B+1] int32 -> [1, total_s, H, D] or [1, H, total_s, D].
at::Tensor TryUnpackVarlenSeq(const at::Tensor& x_pad, const at::Tensor& cu_seqlens,
                              int64_t total_s, bool transpose_bshd);

}  // namespace flagos::nvidia
