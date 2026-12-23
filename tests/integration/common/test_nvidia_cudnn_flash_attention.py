# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import pytest
import torch
import torch.nn.functional as F

import torch_fl


def _has_cudnn_flash_attn() -> bool:
    return (
        torch_fl._platform.build_info().vendor == "nvidia"
        and torch_fl.flagos.is_available()
        and hasattr(torch.ops.flagos, "cudnn_flash_attn_varlen_fwd")
    )


def _ref_sdpa(
    q, k, v, *, attn_mask=None, is_causal=False, scale=None, enable_gqa=False
):
    return F.scaled_dot_product_attention(
        q.float(),
        k.float(),
        v.float(),
        attn_mask=attn_mask.float()
        if (attn_mask is not None and attn_mask.is_floating_point())
        else attn_mask,
        is_causal=is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


@pytest.mark.anyplatform
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("hq,hkv", [(8, 8), (8, 2)])
def test_sdpa_cudnn_autograd_gqa_and_bucketing(dtype, is_causal, hq, hkv):
    if not _has_cudnn_flash_attn():
        pytest.skip("NVIDIA cuDNN v9 FlashAttention-2 not compiled in this build")

    torch.manual_seed(42)
    # Use a non-power-of-2 sequence length to exercise bucket padding & narrowing.
    b, s, d = 2, 137, 64
    q_cpu = torch.randn(b, hq, s, d, dtype=dtype, requires_grad=True)
    k_cpu = torch.randn(b, hkv, s, d, dtype=dtype, requires_grad=True)
    v_cpu = torch.randn(b, hkv, s, d, dtype=dtype, requires_grad=True)
    grad_cpu = torch.randn(b, hq, s, d, dtype=dtype)

    ref_out = _ref_sdpa(
        q_cpu, k_cpu, v_cpu, is_causal=is_causal, enable_gqa=(hq != hkv)
    )
    ref_out.backward(grad_cpu.float())

    dev = torch.device("flagos:0")
    q = q_cpu.detach().to(dev).requires_grad_(True)
    k = k_cpu.detach().to(dev).requires_grad_(True)
    v = v_cpu.detach().to(dev).requires_grad_(True)

    out = F.scaled_dot_product_attention(
        q, k, v, is_causal=is_causal, enable_gqa=(hq != hkv)
    )
    out.backward(grad_cpu.to(dev))
    torch.flagos.synchronize()

    atol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(out.cpu().float(), ref_out, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        q.grad.cpu().float(), q_cpu.grad.float(), atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        k.grad.cpu().float(), k_cpu.grad.float(), atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        v.grad.cpu().float(), v_cpu.grad.float(), atol=atol, rtol=rtol
    )


@pytest.mark.anyplatform
@pytest.mark.parametrize("mask_kind", ["bool", "float"])
def test_sdpa_cudnn_with_4d_mask_fwd_and_bwd(mask_kind):
    if not _has_cudnn_flash_attn():
        pytest.skip("NVIDIA cuDNN v9 FlashAttention-2 not compiled in this build")

    torch.manual_seed(7)
    b, h, sq, sk, d = 2, 4, 96, 112, 64
    q_cpu = torch.randn(b, h, sq, d, dtype=torch.bfloat16, requires_grad=True)
    k_cpu = torch.randn(b, h, sk, d, dtype=torch.bfloat16, requires_grad=True)
    v_cpu = torch.randn(b, h, sk, d, dtype=torch.bfloat16, requires_grad=True)
    grad_cpu = torch.randn(b, h, sq, d, dtype=torch.bfloat16)

    if mask_kind == "bool":
        mask_cpu = torch.ones(b, 1, sq, sk, dtype=torch.bool)
        mask_cpu[:, :, :, 80:] = False
    else:
        mask_cpu = torch.zeros(b, 1, sq, sk, dtype=torch.bfloat16)
        mask_cpu[:, :, :, 80:] = float("-inf")

    ref_out = _ref_sdpa(q_cpu, k_cpu, v_cpu, attn_mask=mask_cpu)
    ref_out.backward(grad_cpu.float())

    dev = torch.device("flagos:0")
    q = q_cpu.detach().to(dev).requires_grad_(True)
    k = k_cpu.detach().to(dev).requires_grad_(True)
    v = v_cpu.detach().to(dev).requires_grad_(True)
    mask = mask_cpu.to(dev)

    # Exercise both no_grad (TryCuDnnAttentionWithMask) and autograd paths.
    with torch.no_grad():
        out_nograd = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    out.backward(grad_cpu.to(dev))
    torch.flagos.synchronize()

    torch.testing.assert_close(out_nograd.cpu().float(), ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out.cpu().float(), ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        q.grad.cpu().float(), q_cpu.grad.float(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        k.grad.cpu().float(), k_cpu.grad.float(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        v.grad.cpu().float(), v_cpu.grad.float(), atol=2e-2, rtol=2e-2
    )


@pytest.mark.anyplatform
def test_cudnn_flash_attn_padded_with_left_pad_fwd_and_bwd():
    if not _has_cudnn_flash_attn():
        pytest.skip("NVIDIA cuDNN v9 FlashAttention-2 not compiled in this build")

    torch.manual_seed(11)
    b, hq, hkv, s, d = 3, 8, 2, 128, 64
    left_pads = [0, 12, 5]
    valid_lens = [100, 90, 77]
    scale = 1.0 / math.sqrt(d)

    q_cpu = torch.randn(b, hq, s, d, dtype=torch.bfloat16)
    k_cpu = torch.randn(b, hkv, s, d, dtype=torch.bfloat16)
    v_cpu = torch.randn(b, hkv, s, d, dtype=torch.bfloat16)
    grad_bshd_cpu = torch.randn(b, s, hq, d, dtype=torch.bfloat16)

    dev = torch.device("flagos:0")
    seq_len = torch.tensor(valid_lens, dtype=torch.int32, device=dev)
    left_pad = torch.tensor(left_pads, dtype=torch.int32, device=dev)

    out_bshd, q_p, k_p, v_p, out_p, stats, sl_q = (
        torch.ops.flagos.cudnn_flash_attn_padded_fwd(
            q_cpu.to(dev),
            k_cpu.to(dev),
            v_cpu.to(dev),
            seq_len,
            left_pad,
            True,
            scale,
        )
    )
    dq, dk, dv = torch.ops.flagos.cudnn_flash_attn_padded_bwd(
        grad_bshd_cpu.to(dev),
        q_p,
        k_p,
        v_p,
        out_p,
        stats,
        sl_q,
        left_pad,
        s,
        s,
        True,
        scale,
    )
    torch.flagos.synchronize()

    out_actual = out_bshd.cpu().float()
    dq_actual = dq.cpu().float()
    dk_actual = dk.cpu().float()
    dv_actual = dv.cpu().float()

    for i, (lp, vl) in enumerate(zip(left_pads, valid_lens)):
        qi = q_cpu[i : i + 1, :, lp : lp + vl, :].clone().requires_grad_(True)
        ki = k_cpu[i : i + 1, :, lp : lp + vl, :].clone().requires_grad_(True)
        vi = v_cpu[i : i + 1, :, lp : lp + vl, :].clone().requires_grad_(True)
        ref_i = _ref_sdpa(qi, ki, vi, is_causal=True, scale=scale, enable_gqa=True)
        gi = grad_bshd_cpu[i : i + 1, lp : lp + vl, :, :].transpose(1, 2).float()
        ref_i.backward(gi)

        # Valid token window matches reference; padded slots are zeroed.
        torch.testing.assert_close(
            out_actual[i, lp : lp + vl].transpose(0, 1),
            ref_i[0],
            atol=2e-2,
            rtol=2e-2,
        )
        if lp > 0:
            assert torch.all(out_actual[i, :lp] == 0)
            assert torch.all(dq_actual[i, :, :lp] == 0)
        if lp + vl < s:
            assert torch.all(out_actual[i, lp + vl :] == 0)
            assert torch.all(dq_actual[i, :, lp + vl :] == 0)
        torch.testing.assert_close(
            dq_actual[i, :, lp : lp + vl], qi.grad[0].float(), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(
            dk_actual[i, :, lp : lp + vl], ki.grad[0].float(), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(
            dv_actual[i, :, lp : lp + vl], vi.grad[0].float(), atol=2e-2, rtol=2e-2
        )


@pytest.mark.anyplatform
@pytest.mark.parametrize("causal", [False, True])
def test_cudnn_flash_attn_varlen_fwd_and_bwd(causal):
    if not _has_cudnn_flash_attn():
        pytest.skip("NVIDIA cuDNN v9 FlashAttention-2 not compiled in this build")

    torch.manual_seed(23)
    lens = [17, 48, 129, 56]
    total_s = sum(lens)
    max_s = max(lens)
    hq, hkv, d = 8, 2, 64
    scale = 1.0 / math.sqrt(d)

    cu_list = [0]
    for length in lens:
        cu_list.append(cu_list[-1] + length)

    q_cpu = torch.randn(1, hq, total_s, d, dtype=torch.bfloat16)
    k_cpu = torch.randn(1, hkv, total_s, d, dtype=torch.bfloat16)
    v_cpu = torch.randn(1, hkv, total_s, d, dtype=torch.bfloat16)
    grad_bshd_cpu = torch.randn(1, total_s, hq, d, dtype=torch.bfloat16)

    dev = torch.device("flagos:0")
    cu_dev = torch.tensor(cu_list, dtype=torch.int32, device=dev)

    out_bshd, q_p, k_p, v_p, out_p, stats, sl_q = (
        torch.ops.flagos.cudnn_flash_attn_varlen_fwd(
            q_cpu.to(dev),
            k_cpu.to(dev),
            v_cpu.to(dev),
            cu_dev,
            max_s,
            causal,
            scale,
        )
    )
    dq, dk, dv = torch.ops.flagos.cudnn_flash_attn_varlen_bwd(
        grad_bshd_cpu.to(dev),
        q_p,
        k_p,
        v_p,
        out_p,
        stats,
        sl_q,
        cu_dev,
        total_s,
        causal,
        scale,
    )
    torch.flagos.synchronize()

    out_actual = out_bshd.cpu().float()
    dq_actual = dq.cpu().float()
    dk_actual = dk.cpu().float()
    dv_actual = dv.cpu().float()

    for start, end in zip(cu_list[:-1], cu_list[1:]):
        qi = q_cpu[:, :, start:end, :].clone().requires_grad_(True)
        ki = k_cpu[:, :, start:end, :].clone().requires_grad_(True)
        vi = v_cpu[:, :, start:end, :].clone().requires_grad_(True)
        ref_i = _ref_sdpa(qi, ki, vi, is_causal=causal, scale=scale, enable_gqa=True)
        gi = grad_bshd_cpu[:, start:end, :, :].transpose(1, 2).float()
        ref_i.backward(gi)

        torch.testing.assert_close(
            out_actual[0, start:end].transpose(0, 1),
            ref_i[0],
            atol=2e-2,
            rtol=2e-2,
        )
        torch.testing.assert_close(
            dq_actual[0, :, start:end], qi.grad[0].float(), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(
            dk_actual[0, :, start:end], ki.grad[0].float(), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(
            dv_actual[0, :, start:end], vi.grad[0].float(), atol=2e-2, rtol=2e-2
        )
