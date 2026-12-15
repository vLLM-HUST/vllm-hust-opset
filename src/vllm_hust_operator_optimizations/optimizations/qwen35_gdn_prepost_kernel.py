from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton


def num_vectorcores() -> int:
    from vllm_ascend.ops.triton.triton_utils import (
        get_vectorcore_num,
        init_device_properties_triton,
    )

    try:
        return get_vectorcore_num()
    except AssertionError:
        init_device_properties_triton()
        return get_vectorcore_num()


@triton.jit(
    do_not_specialize=[
        "T",
        "stride_qkv_t",
        "stride_b_t",
        "stride_a_t",
        "num_progs",
        "eps",
        "beta",
        "threshold",
    ]
)
def _fused_gdn_post_conv_token_kernel(
    qkv_ptr,
    b_ptr,
    a_ptr,
    A_log_ptr,
    dt_bias_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    g_out_ptr,
    beta_out_ptr,
    T,
    stride_qkv_t,
    stride_b_t,
    stride_a_t,
    num_progs,
    eps,
    beta,
    threshold,
    H_K: tl.constexpr,
    H_V: tl.constexpr,
    D_K: tl.constexpr,
    D_V: tl.constexpr,
    BLK_HV: tl.constexpr,
):
    pid = tl.program_id(0)

    Q_DIM: tl.constexpr = H_K * D_K
    V_OFFSET: tl.constexpr = 2 * Q_DIM
    V_DIM: tl.constexpr = H_V * D_V

    hk_rows = tl.arange(0, H_K)[:, None]
    dk_cols = tl.arange(0, D_K)[None, :]
    qk_offs = hk_rows * D_K + dk_cols
    v_offs = tl.arange(0, V_DIM)

    hv_cols = tl.arange(0, BLK_HV)
    hv_mask = hv_cols < H_V
    neg_exp_A = -tl.exp(
        tl.load(A_log_ptr + hv_cols, mask=hv_mask, other=0.0).to(tl.float32)
    )
    bias_f32 = tl.load(dt_bias_ptr + hv_cols, mask=hv_mask, other=0.0).to(
        tl.float32
    )

    for t in range(pid, T, num_progs):
        src_row = qkv_ptr + t * stride_qkv_t

        q_val = tl.load(src_row + qk_offs).to(tl.float32)
        q_rstd = tl.rsqrt(tl.sum(q_val * q_val, axis=1)[:, None] + eps)
        tl.store(
            q_out_ptr + t * Q_DIM + qk_offs,
            (q_val * q_rstd).to(q_out_ptr.dtype.element_ty),
        )

        k_val = tl.load(src_row + Q_DIM + qk_offs).to(tl.float32)
        k_rstd = tl.rsqrt(tl.sum(k_val * k_val, axis=1)[:, None] + eps)
        tl.store(
            k_out_ptr + t * Q_DIM + qk_offs,
            (k_val * k_rstd).to(k_out_ptr.dtype.element_ty),
        )

        v_val = tl.load(src_row + V_OFFSET + v_offs)
        tl.store(v_out_ptr + t * V_DIM + v_offs, v_val)

        a_val = tl.load(
            a_ptr + t * stride_a_t + hv_cols, mask=hv_mask, other=0.0
        ).to(tl.float32)
        b_val = tl.load(
            b_ptr + t * stride_b_t + hv_cols, mask=hv_mask, other=0.0
        ).to(tl.float32)
        x = a_val + bias_f32
        bx = beta * x
        softplus_x = tl.where(
            bx <= threshold,
            (1.0 / beta) * tl.log(1.0 + tl.exp(tl.minimum(bx, threshold))),
            x,
        )
        g_val = neg_exp_A * softplus_x
        beta_val = tl.sigmoid(b_val)
        tl.store(g_out_ptr + t * H_V + hv_cols, g_val, mask=hv_mask)
        tl.store(
            beta_out_ptr + t * H_V + hv_cols,
            beta_val.to(beta_out_ptr.dtype.element_ty),
            mask=hv_mask,
        )


@triton.jit(do_not_specialize=["M", "stride_z_m", "num_progs", "eps"])
def _fused_gdn_gated_rmsnorm_token_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    y_ptr,
    M,
    stride_z_m,
    num_progs,
    eps,
    H_V: tl.constexpr,
    D_V: tl.constexpr,
):
    pid = tl.program_id(0)
    V_DIM: tl.constexpr = H_V * D_V
    hv_rows = tl.arange(0, H_V)[:, None]
    dv_cols = tl.arange(0, D_V)[None, :]
    offs_2d = hv_rows * D_V + dv_cols

    w = tl.load(w_ptr + tl.arange(0, D_V)).to(tl.float32)[None, :]

    for m in range(pid, M, num_progs):
        x = tl.load(x_ptr + m * V_DIM + offs_2d).to(tl.float32)
        z = tl.load(z_ptr + m * stride_z_m + offs_2d).to(tl.float32)

        var = tl.sum(x * x, axis=1)[:, None] / D_V
        rstd = 1.0 / tl.sqrt(var + eps)
        y = (x * rstd) * w
        y = y * (z * tl.sigmoid(z))
        tl.store(y_ptr + m * V_DIM + offs_2d, y.to(y_ptr.dtype.element_ty))


def fused_gdn_post_conv_prep(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t_len = mixed_qkv.shape[0]
    dtype = mixed_qkv.dtype
    device = mixed_qkv.device

    q_out = torch.empty((1, t_len, num_k_heads, head_k_dim), dtype=dtype, device=device)
    k_out = torch.empty((1, t_len, num_k_heads, head_k_dim), dtype=dtype, device=device)
    v_out = torch.empty((1, t_len, num_v_heads, head_v_dim), dtype=dtype, device=device)
    g_out = torch.empty((1, t_len, num_v_heads), dtype=torch.float32, device=device)
    beta_out = torch.empty((1, t_len, num_v_heads), dtype=b.dtype, device=device)
    if t_len == 0:
        return q_out, k_out, v_out, g_out, beta_out

    num_cores = num_vectorcores()
    grid_size = min(num_cores, t_len)
    blk_hv = max(16, triton.next_power_of_2(num_v_heads))

    _fused_gdn_post_conv_token_kernel[(grid_size,)](
        mixed_qkv,
        b,
        a,
        A_log,
        dt_bias,
        q_out,
        k_out,
        v_out,
        g_out,
        beta_out,
        t_len,
        mixed_qkv.stride(0),
        b.stride(0),
        a.stride(0),
        grid_size,
        eps,
        beta,
        threshold,
        H_K=num_k_heads,
        H_V=num_v_heads,
        D_K=head_k_dim,
        D_V=head_v_dim,
        BLK_HV=blk_hv,
    )
    return q_out, k_out, v_out, g_out, beta_out


def fused_gdn_gated_rmsnorm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    m_len, h_v, d_v = x.shape
    y = torch.empty((m_len, h_v * d_v), dtype=x.dtype, device=x.device)
    if m_len == 0:
        return y

    num_cores = num_vectorcores()
    grid_size = min(num_cores, m_len)
    _fused_gdn_gated_rmsnorm_token_kernel[(grid_size,)](
        x,
        z,
        weight,
        y,
        m_len,
        z.stride(0),
        grid_size,
        eps,
        H_V=h_v,
        D_V=d_v,
    )
    return y
