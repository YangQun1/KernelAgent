import torch
import triton
import triton.language as tl

# ============================================================
# Kernel 1: Batched matrix multiplication for linear projections
# Computes: output[b, n, :] = input[b, n, :] @ weight.T
# where weight is (C_out, C_in), so weight.T is (C_in, C_out)
# ============================================================
@triton.jit
def _matmul_kernel(
    x_ptr, w_ptr, out_ptr,
    B, N, C_in, C_out,
    stride_xb, stride_xn, stride_xc,
    stride_wout, stride_win,
    stride_ob, stride_on, stride_oc,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Batched linear projection: out = x @ W^T for each (b, tile_m, tile_n)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    # Accumulator in fp32
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, C_in, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)

        # Load x tile: (BLOCK_M, BLOCK_K)
        x_ptrs = x_ptr + pid_b * stride_xb + offs_m[:, None] * stride_xn + offs_k[None, :] * stride_xc
        x_mask = (offs_m[:, None] < N) & (offs_k[None, :] < C_in)
        x_tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

        # Load w tile: weight is (C_out, C_in), we want W^T which is (C_in, C_out)
        # So we load w[offs_n, offs_k] and transpose
        w_ptrs = w_ptr + offs_n[:, None] * stride_wout + offs_k[None, :] * stride_win
        w_mask = (offs_n[:, None] < C_out) & (offs_k[None, :] < C_in)
        w_tile = tl.load(w_ptrs, mask=w_mask, other=0.0)

        # x_tile: (BLOCK_M, BLOCK_K), w_tile: (BLOCK_N, BLOCK_K)
        # We want x @ W^T = x_tile @ w_tile^T
        acc += tl.dot(x_tile, tl.trans(w_tile))

    # Store result
    out_ptrs = out_ptr + pid_b * stride_ob + offs_m[:, None] * stride_on + offs_n[None, :] * stride_oc
    out_mask = (offs_m[:, None] < N) & (offs_n[None, :] < C_out)
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=out_mask)


# ============================================================
# Kernel 2: Fused scaled dot-product attention
# For each (batch, head): computes softmax(Q @ K^T * scale) @ V
# Q, K, V shape: (B*n_heads, N, d_k)
# Output shape: (B*n_heads, N, d_k)
# Uses online softmax for numerical stability
# ============================================================
@triton.jit
def _fused_attention_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr,
    N, d_k,
    stride_qb, stride_qn, stride_qd,
    stride_kb, stride_kn, stride_kd,
    stride_vb, stride_vn, stride_vd,
    stride_ob, stride_on, stride_od,
    scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """
    Fused attention: softmax(Q @ K^T * scale) @ V
    Each program handles one (batch_head, tile_m) block of rows of the output.
    Uses online softmax (two-pass within tiles) for numerical stability.
    """
    pid_m = tl.program_id(0)  # which block of query rows
    pid_bh = tl.program_id(1)  # which batch*head

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # query row indices
    offs_d = tl.arange(0, BLOCK_D)  # head dim indices

    # Load Q block: (BLOCK_M, BLOCK_D)
    q_ptrs = q_ptr + pid_bh * stride_qb + offs_m[:, None] * stride_qn + offs_d[None, :] * stride_qd
    q_mask = (offs_m[:, None] < N) & (offs_d[None, :] < d_k)
    q_block = tl.load(q_ptrs, mask=q_mask, other=0.0).to(tl.float32)

    # Initialize online softmax state
    m_i = tl.full((BLOCK_M,), value=-1e20, dtype=tl.float32)  # running max
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)  # running sum of exp
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)  # running weighted sum

    # Iterate over K/V blocks
    for n_start in range(0, N, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)

        # Load K block: (BLOCK_N, BLOCK_D)
        k_ptrs = k_ptr + pid_bh * stride_kb + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        k_mask = (offs_n[:, None] < N) & (offs_d[None, :] < d_k)
        k_block = tl.load(k_ptrs, mask=k_mask, other=0.0).to(tl.float32)

        # Compute QK^T: (BLOCK_M, BLOCK_N)
        qk = tl.dot(q_block.to(q_ptr.dtype.element_ty), tl.trans(k_block.to(k_ptr.dtype.element_ty))).to(tl.float32)
        qk = qk * scale

        # Mask out-of-bounds columns
        n_mask = offs_n[None, :] < N
        qk = tl.where(n_mask, qk, -1e20)

        # Online softmax update
        m_ij = tl.max(qk, axis=1)  # (BLOCK_M,)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])

        # Update accumulator
        l_new = alpha * l_i + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        # Load V block: (BLOCK_N, BLOCK_D)
        v_ptrs = v_ptr + pid_bh * stride_vb + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        v_mask = (offs_n[:, None] < N) & (offs_d[None, :] < d_k)
        v_block = tl.load(v_ptrs, mask=v_mask, other=0.0).to(tl.float32)

        # acc += P @ V
        acc += tl.dot(p.to(v_ptr.dtype.element_ty), v_block.to(v_ptr.dtype.element_ty)).to(tl.float32)

        m_i = m_new
        l_i = l_new

    # Normalize
    acc = acc / l_i[:, None]

    # Store output
    out_ptrs = out_ptr + pid_bh * stride_ob + offs_m[:, None] * stride_on + offs_d[None, :] * stride_od
    out_mask = (offs_m[:, None] < N) & (offs_d[None, :] < d_k)
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=out_mask)


def _linear_projection(x, weight, B, N, C_in, C_out):
    """Launch matmul kernel for batched linear projection: x @ weight.T"""
    out = torch.empty((B, N, C_out), device=x.device, dtype=x.dtype)

    BLOCK_M = 32
    BLOCK_N = 32
    BLOCK_K = 32

    grid = (
        triton.cdiv(N, BLOCK_M),
        triton.cdiv(C_out, BLOCK_N),
        B,
    )

    _matmul_kernel[grid](
        x, weight, out,
        B, N, C_in, C_out,
        x.stride(0), x.stride(1), x.stride(2),
        weight.stride(0), weight.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return out


def kernel_function(
    x,
    q_weight=None,
    k_weight=None,
    v_weight=None,
    out_weight=None,
    n_heads=8,
    scale=None,
):
    """
    Multi-head self-attention implemented entirely with Triton kernels.
    
    Fused stages:
    - Stage 1: Q projection (Triton matmul kernel)
    - Stage 2: K projection (Triton matmul kernel)  
    - Stage 3: V projection (Triton matmul kernel)
    - Stage 4: Fused scaled dot-product attention (QK^T * scale -> softmax -> @V)
      This fuses the score computation, softmax, and value aggregation into one kernel
      using online softmax for numerical stability.
    - Stage 5: Output projection (Triton matmul kernel)
    
    Full fusion of all stages into a single kernel is infeasible because the Q/K/V
    projections produce intermediate tensors of size (B, N, C) that are consumed
    by the attention in a non-trivial tiled pattern across the sequence dimension.
    However, the attention core (stages 4) is fully fused.
    """
    B, N, C = x.shape

    if q_weight is None:
        q_weight = torch.eye(C, device=x.device, dtype=x.dtype)
    if k_weight is None:
        k_weight = torch.eye(C, device=x.device, dtype=x.dtype)
    if v_weight is None:
        v_weight = torch.eye(C, device=x.device, dtype=x.dtype)
    if out_weight is None:
        out_weight = torch.eye(C, device=x.device, dtype=x.dtype)

    d_k = C // n_heads
    if scale is None:
        scale = d_k**-0.5

    # Stage 1-3: Linear projections using Triton matmul
    q = _linear_projection(x, q_weight, B, N, C, C)
    k = _linear_projection(x, k_weight, B, N, C, C)
    v = _linear_projection(x, v_weight, B, N, C, C)

    # Reshape to (B, n_heads, N, d_k) then merge batch and head dims -> (B*n_heads, N, d_k)
    q = q.view(B, N, n_heads, d_k).permute(0, 2, 1, 3).contiguous()
    k = k.view(B, N, n_heads, d_k).permute(0, 2, 1, 3).contiguous()
    v = v.view(B, N, n_heads, d_k).permute(0, 2, 1, 3).contiguous()

    BH = B * n_heads
    q_flat = q.view(BH, N, d_k)
    k_flat = k.view(BH, N, d_k)
    v_flat = v.view(BH, N, d_k)

    # Stage 4: Fused attention
    attn_out = torch.empty_like(q_flat)

    # Choose block sizes - d_k must fit in BLOCK_D
    # d_k is typically 32 here; use power-of-2 block sizes
    BLOCK_D = max(16, triton.next_power_of_2(d_k))
    BLOCK_M = 32
    BLOCK_N = 32

    grid_attn = (triton.cdiv(N, BLOCK_M), BH)

    _fused_attention_kernel[grid_attn](
        q_flat, k_flat, v_flat, attn_out,
        N, d_k,
        q_flat.stride(0), q_flat.stride(1), q_flat.stride(2),
        k_flat.stride(0), k_flat.stride(1), k_flat.stride(2),
        v_flat.stride(0), v_flat.stride(1), v_flat.stride(2),
        attn_out.stride(0), attn_out.stride(1), attn_out.stride(2),
        scale,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D,
    )

    # Reshape back: (BH, N, d_k) -> (B, n_heads, N, d_k) -> (B, N, n_heads, d_k) -> (B, N, C)
    attn_out = attn_out.view(B, n_heads, N, d_k).permute(0, 2, 1, 3).contiguous().view(B, N, C)

    # Stage 5: Output projection
    result = _linear_projection(attn_out, out_weight, B, N, C, C)

    return result