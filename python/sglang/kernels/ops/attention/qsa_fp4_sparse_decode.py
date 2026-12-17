# SPDX-License-Identifier: Apache-2.0
"""QSA sparse decode/verify attention straight from the KV pool (FP4 or BF16).

Each query row attends to the positions in its row of ``topk_indices`` (logical,
block-expanded; out-of-range or negative entries are skipped). K/V are read from
the FP4 pool through ``req_to_token`` and dequantized in registers, so no BF16
copy of the selected rows is materialized.

At small row counts (or in batch-invariant mode), splits ``topk`` across CTAs
and merges partials in a second kernel. At higher row counts (``rows >= 16``),
scales ``num_splits`` down to ~6 CTAs/SM and switches to a zero-scratch
single-pass path once ``rows * heads_kv >= 6 * num_sms`` (FP4, BF16, and HND).
"""

from __future__ import annotations

from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=16)
def _device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


# (positions per split, positions per inner step); measured on RTX PRO 6000 at
# 2,051 positions per row: FP4 8 rows 13.8 us, 4 rows 11.0 us; BF16 8 rows 22.1 us.
# Each split rounds its probabilities to BF16, so batch-invariant mode keeps one tiling.
def _tiling(rows: int, fp4: bool, batch_invariant: bool) -> tuple[int, int]:
    return (64, 64) if fp4 and rows >= 8 and not batch_invariant else (32, 32)


def _adaptive_num_splits(rows: int, heads_kv: int, num_tiles: int, num_sms: int) -> int:
    if num_tiles <= 1:
        return 1
    return min(num_tiles, triton.cdiv(max(1, 6 * num_sms), max(1, rows * heads_kv)))


@triton.jit
def _e2m1_times_scale(nib, scale):
    """Exact E2M1 nibble value (built from its bits) times an FP32 scale."""
    e = (nib >> 1) & 3
    m = nib & 1
    bits = tl.where(e > 0, ((e + 126) << 23) | (m << 22), m * 0x3F000000)
    bits = bits | ((nib & 8) << 28)
    return bits.to(tl.float32, bitcast=True) * scale


@triton.jit
def _load_fp4_rows(CODES, SCALES, kv_row, valid, HALF: tl.constexpr):
    """Even/odd dimensions [BLOCK_N, HALF] of the selected FP4 rows, in BF16."""
    cols = tl.arange(0, HALF)
    vmask = valid[:, None]
    byte = tl.load(
        CODES + kv_row[:, None] * HALF + cols[None, :], mask=vmask, other=0
    ).to(tl.int32)
    sc_cols = tl.arange(0, HALF // 8)
    sc = tl.load(
        SCALES + kv_row[:, None] * (HALF // 8) + sc_cols[None, :], mask=vmask, other=0
    )
    sc = sc.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sc = tl.reshape(
        tl.broadcast_to(sc[:, :, None], (sc.shape[0], HALF // 8, 8)),
        (sc.shape[0], HALF),
    )
    lo = _e2m1_times_scale(byte & 15, sc).to(tl.bfloat16)
    hi = _e2m1_times_scale(byte >> 4, sc).to(tl.bfloat16)
    return lo, hi


@triton.jit
def _load_bf16_rows(POOL, kv_row, valid, HALF: tl.constexpr):
    """Even/odd dimensions [BLOCK_N, HALF] of the selected BF16 rows."""
    cols = tl.arange(0, HALF)
    base = POOL + kv_row[:, None] * (2 * HALF)
    vmask = valid[:, None]
    even = tl.load(base + 2 * cols[None, :], mask=vmask, other=0.0)
    odd = tl.load(base + 2 * cols[None, :] + 1, mask=vmask, other=0.0)
    return even.to(tl.bfloat16), odd.to(tl.bfloat16)


@triton.jit
def _qsa_fp4_split_kernel(
    Q,
    KC,
    VC,
    KS,
    VS,
    REQ_TO_TOKEN,
    ROW_REQ,
    IDX,
    SEQ_LENS,
    M_OUT,
    L_OUT,
    ACC_OUT,
    scale,
    stride_q_row,
    req_stride,
    idx_stride,
    topk,
    num_splits,
    HEADS_KV: tl.constexpr,
    GROUP: tl.constexpr,
    GROUP_PAD: tl.constexpr,
    D: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP4: tl.constexpr,
    PAGE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    heads_q: tl.constexpr = HEADS_KV * GROUP
    HALF: tl.constexpr = D // 2
    g = tl.arange(0, GROUP_PAD)
    half = tl.arange(0, HALF)
    q_rows = Q + row * stride_q_row + (kvh * GROUP + g)[:, None] * D
    gmask = (g < GROUP)[:, None]
    # Even and odd dimensions pair with the low and high nibble of each code byte.
    q_even = tl.load(q_rows + 2 * half[None, :], mask=gmask, other=0.0)
    q_odd = tl.load(q_rows + 2 * half[None, :] + 1, mask=gmask, other=0.0)
    length = tl.load(SEQ_LENS + row)
    req = tl.load(ROW_REQ + row).to(tl.int64)

    m_i = tl.full((GROUP_PAD,), float("-inf"), tl.float32)
    l_i = tl.zeros((GROUP_PAD,), tl.float32)
    acc_even = tl.zeros((GROUP_PAD, HALF), tl.float32)
    acc_odd = tl.zeros((GROUP_PAD, HALF), tl.float32)
    start = split * CHUNK
    for n0 in range(0, CHUNK, BLOCK_N):
        cols = start + n0 + tl.arange(0, BLOCK_N)
        pos = tl.load(IDX + row * idx_stride + cols, mask=cols < topk, other=-1)
        valid = (pos >= 0) & (pos < length)
        slot = tl.load(
            REQ_TO_TOKEN + req * req_stride + tl.where(valid, pos, 0),
            mask=valid,
            other=0,
        ).to(tl.int64)
        if PAGE == 0:
            kv_row = slot * HEADS_KV + kvh
        else:
            # HND pool [pages, heads_kv, PAGE, D]: a page holds each head's rows together.
            kv_row = ((slot // PAGE) * HEADS_KV + kvh) * PAGE + slot % PAGE
        if FP4:
            k_lo, k_hi = _load_fp4_rows(KC, KS, kv_row, valid, HALF)
        else:
            k_lo, k_hi = _load_bf16_rows(KC, kv_row, valid, HALF)
        s = tl.dot(q_even, tl.trans(k_lo)) + tl.dot(q_odd, tl.trans(k_hi))
        s = tl.where(valid[None, :], s * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if FP4:
            v_lo, v_hi = _load_fp4_rows(VC, VS, kv_row, valid, HALF)
        else:
            v_lo, v_hi = _load_bf16_rows(VC, kv_row, valid, HALF)
        pb = p.to(tl.bfloat16)
        acc_even = acc_even * alpha[:, None] + tl.dot(pb, v_lo)
        acc_odd = acc_odd * alpha[:, None] + tl.dot(pb, v_hi)
        m_i = m_new

    head = kvh * GROUP + g
    base = (row * heads_q + head) * num_splits + split
    keep = g < GROUP
    tl.store(M_OUT + base, m_i, mask=keep)
    tl.store(L_OUT + base, l_i, mask=keep)
    out_rows = ACC_OUT + base[:, None] * D
    tl.store(out_rows + 2 * half[None, :], acc_even, mask=keep[:, None])
    tl.store(out_rows + 2 * half[None, :] + 1, acc_odd, mask=keep[:, None])


@triton.jit
def _qsa_tile_update(
    q_even,
    q_odd,
    k_lo,
    k_hi,
    v_lo,
    v_hi,
    valid_mask,
    scale,
    m_i,
    l_i,
    acc_even,
    acc_odd,
):
    s = tl.dot(q_even, tl.trans(k_lo)) + tl.dot(q_odd, tl.trans(k_hi))
    s = tl.where(valid_mask, s * scale, float("-inf"))
    # Per-tile-max FP32 merge keeps split-K BF16 probability rounding exact.
    m_tile = tl.max(s, axis=1)
    m_tile_safe = tl.where(m_tile == float("-inf"), 0.0, m_tile)
    p_f32 = tl.exp(s - m_tile_safe[:, None])
    pb = p_f32.to(tl.bfloat16)
    l_tile = tl.sum(p_f32, axis=1)
    pv_even = tl.dot(pb, v_lo)
    pv_odd = tl.dot(pb, v_hi)
    m_new = tl.maximum(m_i, m_tile)
    m_new_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp(m_i - m_new_safe)
    beta = tl.where(m_tile == float("-inf"), 0.0, tl.exp(m_tile - m_new_safe))
    l_new = l_i * alpha + l_tile * beta
    acc_even_new = acc_even * alpha[:, None] + pv_even * beta[:, None]
    acc_odd_new = acc_odd * alpha[:, None] + pv_odd * beta[:, None]
    return m_new, l_new, acc_even_new, acc_odd_new


@triton.jit
def _qsa_fp4_high_batch_kernel(
    Q,
    KC,
    VC,
    KS,
    VS,
    REQ_TO_TOKEN,
    ROW_REQ,
    IDX,
    SEQ_LENS,
    M_OUT,
    L_OUT,
    ACC_OUT,
    OUT,
    scale,
    stride_q_row,
    stride_out_row,
    req_stride,
    idx_stride,
    topk,
    num_tiles,
    num_splits,
    HEADS_KV: tl.constexpr,
    GROUP: tl.constexpr,
    GROUP_PAD: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    FP4: tl.constexpr,
    PAGE: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    kvh = tl.program_id(1)
    split = 0 if SINGLE_PASS else tl.program_id(2)
    heads_q: tl.constexpr = HEADS_KV * GROUP
    HALF: tl.constexpr = D // 2
    g = tl.arange(0, GROUP_PAD)
    half = tl.arange(0, HALF)
    q_rows = Q + row * stride_q_row + (kvh * GROUP + g)[:, None] * D
    gmask = (g < GROUP)[:, None]
    q_even = tl.load(q_rows + 2 * half[None, :], mask=gmask, other=0.0)
    q_odd = tl.load(q_rows + 2 * half[None, :] + 1, mask=gmask, other=0.0)
    length = tl.load(SEQ_LENS + row)
    req = tl.load(ROW_REQ + row).to(tl.int64)

    m_i = tl.full((GROUP_PAD,), float("-inf"), tl.float32)
    l_i = tl.zeros((GROUP_PAD,), tl.float32)
    acc_even = tl.zeros((GROUP_PAD, HALF), tl.float32)
    acc_odd = tl.zeros((GROUP_PAD, HALF), tl.float32)
    tile_start = 0 if SINGLE_PASS else (split * num_tiles) // num_splits
    tile_end = num_tiles if SINGLE_PASS else ((split + 1) * num_tiles) // num_splits
    for tile_idx in range(tile_start, tile_end):
        cols = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
        pos = tl.load(IDX + row * idx_stride + cols, mask=cols < topk, other=-1)
        valid = (pos >= 0) & (pos < length)
        if tl.max(valid.to(tl.int32), axis=0) != 0:
            slot = tl.load(
                REQ_TO_TOKEN + req * req_stride + tl.where(valid, pos, 0),
                mask=valid,
                other=0,
            ).to(tl.int64)
            if PAGE == 0:
                kv_row = slot * HEADS_KV + kvh
            else:
                kv_row = ((slot // PAGE) * HEADS_KV + kvh) * PAGE + slot % PAGE
            if FP4:
                k_lo, k_hi = _load_fp4_rows(KC, KS, kv_row, valid, HALF)
                v_lo, v_hi = _load_fp4_rows(VC, VS, kv_row, valid, HALF)
            else:
                k_lo, k_hi = _load_bf16_rows(KC, kv_row, valid, HALF)
                v_lo, v_hi = _load_bf16_rows(VC, kv_row, valid, HALF)
            m_i, l_i, acc_even, acc_odd = _qsa_tile_update(
                q_even, q_odd, k_lo, k_hi, v_lo, v_hi, valid[None, :], scale, m_i, l_i, acc_even, acc_odd
            )

    keep = g < GROUP
    if SINGLE_PASS:
        denom = tl.where(l_i > 0.0, l_i, 1.0)
        out_even = (acc_even / denom[:, None]).to(OUT.dtype.element_ty)
        out_odd = (acc_odd / denom[:, None]).to(OUT.dtype.element_ty)
        out_full = tl.interleave(out_even, out_odd)
        dims = tl.arange(0, D)
        out_rows = OUT + row * stride_out_row + (kvh * GROUP + g)[:, None] * D
        tl.store(out_rows + dims[None, :], out_full, mask=keep[:, None])
    else:
        head = kvh * GROUP + g
        base = (row * heads_q + head) * num_splits + split
        tl.store(M_OUT + base, m_i, mask=keep)
        tl.store(L_OUT + base, l_i, mask=keep)
        out_rows = ACC_OUT + base[:, None] * D
        tl.store(out_rows + 2 * half[None, :], acc_even, mask=keep[:, None])
        tl.store(out_rows + 2 * half[None, :] + 1, acc_odd, mask=keep[:, None])


@triton.jit
def _qsa_fp4_packed_single_pass_kernel(
    Q,
    KC,
    VC,
    KS,
    VS,
    REQ_TO_TOKEN,
    ROW_REQ,
    IDX,
    SEQ_LENS,
    OUT,
    scale,
    stride_q_row,
    stride_out_row,
    req_stride,
    idx_stride,
    rows,
    topk,
    num_tiles,
    HEADS_KV: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PACK: tl.constexpr,
    PACK_PAD: tl.constexpr,
):
    """Pack PACK consecutive rows of the same request into one CTA (PACK_PAD * GROUP MMA rows).

    Checks per-tile column agreement across all PACK rows: matching tiles share one FP4 K/V load
    and dequantization; divergent tiles and mixed-request packs fall back per-row on-device.
    """
    group_id = tl.program_id(0).to(tl.int64)
    kvh = tl.program_id(1)
    r0 = group_id * PACK
    has_all = (r0 + PACK - 1) < rows
    HALF: tl.constexpr = D // 2
    M_PAD: tl.constexpr = PACK_PAD * GROUP
    half = tl.arange(0, HALF)
    p = tl.arange(0, PACK_PAD)
    pmask = p < PACK

    req0 = tl.load(ROW_REQ + r0).to(tl.int64)
    safe_r = tl.where(has_all & pmask, r0 + p, r0)
    reqs = tl.load(ROW_REQ + safe_r).to(tl.int64)
    same_req = tl.min(((~pmask) | (reqs == req0)).to(tl.int32), axis=0) == 1
    can_pack = has_all & same_req

    if can_pack:
        m = tl.arange(0, M_PAD)
        sub_row = m // GROUP
        local_g = m % GROUP
        active_m = sub_row < PACK
        q_row_idx = r0 + tl.minimum(sub_row, PACK - 1)
        q_ptr = Q + q_row_idx[:, None] * stride_q_row + (kvh * GROUP + local_g)[:, None] * D
        q_even = tl.load(q_ptr + 2 * half[None, :], mask=active_m[:, None], other=0.0)
        q_odd = tl.load(q_ptr + 2 * half[None, :] + 1, mask=active_m[:, None], other=0.0)
        lens = tl.load(SEQ_LENS + safe_r, mask=pmask, other=0)

        m_i = tl.full((M_PAD,), float("-inf"), tl.float32)
        l_i = tl.zeros((M_PAD,), tl.float32)
        acc_even = tl.zeros((M_PAD, HALF), tl.float32)
        acc_odd = tl.zeros((M_PAD, HALF), tl.float32)

        for tile_idx in range(0, num_tiles):
            cols = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
            cmask = cols < topk
            pos2d = tl.load(
                IDX + safe_r[:, None] * idx_stride + cols[None, :],
                mask=pmask[:, None] & cmask[None, :],
                other=-1,
            )
            val2d = pmask[:, None] & (pos2d >= 0) & (pos2d < lens[:, None])
            valid_any = tl.max(val2d.to(tl.int32), axis=0) != 0
            if tl.max(valid_any.to(tl.int32), axis=0) != 0:
                pos_max = tl.max(tl.where(val2d, pos2d, -1), axis=0)
                pos_min = tl.min(tl.where(val2d, pos2d, 2147483647), axis=0)
                all_compat = (
                    tl.min(((~valid_any) | (pos_max == pos_min)).to(tl.int32), axis=0) == 1
                )
                if all_compat:
                    slot = tl.load(
                        REQ_TO_TOKEN + req0 * req_stride + tl.where(valid_any, pos_max, 0),
                        mask=valid_any,
                        other=0,
                    ).to(tl.int64)
                    kv_row = slot * HEADS_KV + kvh
                    k_lo, k_hi = _load_fp4_rows(KC, KS, kv_row, valid_any, HALF)
                    v_lo, v_hi = _load_fp4_rows(VC, VS, kv_row, valid_any, HALF)
                    valid_m = tl.reshape(
                        tl.broadcast_to(val2d[:, None, :], (PACK_PAD, GROUP, BLOCK_N)),
                        (M_PAD, BLOCK_N),
                    )
                    m_i, l_i, acc_even, acc_odd = _qsa_tile_update(
                        q_even, q_odd, k_lo, k_hi, v_lo, v_hi, valid_m, scale, m_i, l_i, acc_even, acc_odd
                    )
                else:
                    for sub in tl.static_range(0, PACK):
                        sub_r = r0 + sub
                        sub_len = tl.load(SEQ_LENS + sub_r)
                        sub_p = tl.load(IDX + sub_r * idx_stride + cols, mask=cmask, other=-1)
                        sub_v = (sub_p >= 0) & (sub_p < sub_len)
                        if tl.max(sub_v.to(tl.int32), axis=0) != 0:
                            slot = tl.load(
                                REQ_TO_TOKEN + req0 * req_stride + tl.where(sub_v, sub_p, 0),
                                mask=sub_v,
                                other=0,
                            ).to(tl.int64)
                            kv_row = slot * HEADS_KV + kvh
                            k_lo, k_hi = _load_fp4_rows(KC, KS, kv_row, sub_v, HALF)
                            v_lo, v_hi = _load_fp4_rows(VC, VS, kv_row, sub_v, HALF)
                            m_n, l_n, ae_n, ao_n = _qsa_tile_update(
                                q_even, q_odd, k_lo, k_hi, v_lo, v_hi, sub_v[None, :], scale, m_i, l_i, acc_even, acc_odd
                            )
                            rm = sub_row == sub
                            m_i = tl.where(rm, m_n, m_i)
                            l_i = tl.where(rm, l_n, l_i)
                            acc_even = tl.where(rm[:, None], ae_n, acc_even)
                            acc_odd = tl.where(rm[:, None], ao_n, acc_odd)

        denom = tl.where(l_i > 0.0, l_i, 1.0)
        out_even = (acc_even / denom[:, None]).to(OUT.dtype.element_ty)
        out_odd = (acc_odd / denom[:, None]).to(OUT.dtype.element_ty)
        out_full = tl.interleave(out_even, out_odd)
        dims = tl.arange(0, D)
        out_ptr = OUT + q_row_idx[:, None] * stride_out_row + (kvh * GROUP + local_g)[:, None] * D
        tl.store(out_ptr + dims[None, :], out_full, mask=active_m[:, None])
    else:
        g = tl.arange(0, 16)
        gmask = (g < GROUP)[:, None]
        dims = tl.arange(0, D)
        for sub in range(0, PACK):
            cur_r = r0 + sub
            if cur_r < rows:
                cur_req = tl.load(ROW_REQ + cur_r).to(tl.int64)
                cur_len = tl.load(SEQ_LENS + cur_r)
                q_ptr = Q + cur_r * stride_q_row + (kvh * GROUP + g)[:, None] * D
                q_even = tl.load(q_ptr + 2 * half[None, :], mask=gmask, other=0.0)
                q_odd = tl.load(q_ptr + 2 * half[None, :] + 1, mask=gmask, other=0.0)
                m_i = tl.full((16,), float("-inf"), tl.float32)
                l_i = tl.zeros((16,), tl.float32)
                acc_even = tl.zeros((16, HALF), tl.float32)
                acc_odd = tl.zeros((16, HALF), tl.float32)
                for tile_idx in range(0, num_tiles):
                    cols = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
                    pos = tl.load(IDX + cur_r * idx_stride + cols, mask=cols < topk, other=-1)
                    valid = (pos >= 0) & (pos < cur_len)
                    if tl.max(valid.to(tl.int32), axis=0) != 0:
                        slot = tl.load(
                            REQ_TO_TOKEN + cur_req * req_stride + tl.where(valid, pos, 0),
                            mask=valid,
                            other=0,
                        ).to(tl.int64)
                        kv_row = slot * HEADS_KV + kvh
                        k_lo, k_hi = _load_fp4_rows(KC, KS, kv_row, valid, HALF)
                        v_lo, v_hi = _load_fp4_rows(VC, VS, kv_row, valid, HALF)
                        m_i, l_i, acc_even, acc_odd = _qsa_tile_update(
                            q_even, q_odd, k_lo, k_hi, v_lo, v_hi, valid[None, :], scale, m_i, l_i, acc_even, acc_odd
                        )
                denom = tl.where(l_i > 0.0, l_i, 1.0)
                out_even = (acc_even / denom[:, None]).to(OUT.dtype.element_ty)
                out_odd = (acc_odd / denom[:, None]).to(OUT.dtype.element_ty)
                out_full = tl.interleave(out_even, out_odd)
                out_ptr = OUT + cur_r * stride_out_row + (kvh * GROUP + g)[:, None] * D
                tl.store(out_ptr + dims[None, :], out_full, mask=gmask)


@triton.jit
def _qsa_fp4_pack4_split_kernel(
    Q,
    KC,
    VC,
    KS,
    VS,
    REQ_TO_TOKEN,
    ROW_REQ,
    IDX,
    SEQ_LENS,
    M_OUT,
    L_OUT,
    ACC_OUT,
    scale,
    stride_q_row,
    req_stride,
    idx_stride,
    rows,
    topk,
    num_tiles,
    num_splits,
    HEADS_KV: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Split-K 4-row-packed QSA FP4 decode (32 MMA rows/CTA, 4x KV amortization).

    Grid: (cdiv(rows, 4), HEADS_KV, num_splits). Writes (M_OUT, L_OUT, ACC_OUT)
    in the layout consumed by `_qsa_fp4_merge_kernel`, preserving per-tile online
    softmax boundaries and falling back per-row whenever KV indices diverge.
    """
    quad_id = tl.program_id(0).to(tl.int64)
    kvh = tl.program_id(1).to(tl.int64)
    split = tl.program_id(2).to(tl.int64)
    r0 = quad_id * 4
    r1 = r0 + 1
    r2 = r0 + 2
    r3 = r0 + 3
    has_all4 = r3 < rows

    num_tiles_i64 = num_tiles.to(tl.int64)
    num_splits_i64 = num_splits.to(tl.int64)
    tile_start = ((split * num_tiles_i64) // num_splits_i64).to(tl.int32)
    tile_end = (((split + 1) * num_tiles_i64) // num_splits_i64).to(tl.int32)

    heads_q: tl.constexpr = HEADS_KV * GROUP
    HALF: tl.constexpr = D // 2
    g32 = tl.arange(0, 32)
    sub_row = g32 >> 3
    local_g = g32 & 7
    half = tl.arange(0, HALF)

    req0 = tl.load(ROW_REQ + r0).to(tl.int64)
    len0 = tl.load(SEQ_LENS + r0)
    safe_r1 = tl.where(has_all4, r1, r0)
    safe_r2 = tl.where(has_all4, r2, r0)
    safe_r3 = tl.where(has_all4, r3, r0)
    req1 = tl.load(ROW_REQ + safe_r1).to(tl.int64)
    req2 = tl.load(ROW_REQ + safe_r2).to(tl.int64)
    req3 = tl.load(ROW_REQ + safe_r3).to(tl.int64)
    len1 = tl.load(SEQ_LENS + safe_r1)
    len2 = tl.load(SEQ_LENS + safe_r2)
    len3 = tl.load(SEQ_LENS + safe_r3)
    can_pack4 = has_all4 & (req0 == req1) & (req0 == req2) & (req0 == req3)

    if can_pack4:
        q_row_idx = r0 + sub_row
        q_ptr = Q + q_row_idx[:, None] * stride_q_row + (kvh * GROUP + local_g)[:, None] * D
        q_even = tl.load(q_ptr + 2 * half[None, :])
        q_odd = tl.load(q_ptr + 2 * half[None, :] + 1)

        m_i = tl.full((32,), float("-inf"), tl.float32)
        l_i = tl.zeros((32,), tl.float32)
        acc_even = tl.zeros((32, HALF), tl.float32)
        acc_odd = tl.zeros((32, HALF), tl.float32)

        for tile_idx in range(tile_start, tile_end):
            cols = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
            cmask = cols < topk
            pos0 = tl.load(IDX + r0 * idx_stride + cols, mask=cmask, other=-1)
            pos1 = tl.load(IDX + r1 * idx_stride + cols, mask=cmask, other=-1)
            pos2 = tl.load(IDX + r2 * idx_stride + cols, mask=cmask, other=-1)
            pos3 = tl.load(IDX + r3 * idx_stride + cols, mask=cmask, other=-1)
            v0 = (pos0 >= 0) & (pos0 < len0)
            v1 = (pos1 >= 0) & (pos1 < len1)
            v2 = (pos2 >= 0) & (pos2 < len2)
            v3 = (pos3 >= 0) & (pos3 < len3)
            valid_any = v0 | v1 | v2 | v3
            if tl.max(valid_any.to(tl.int32), axis=0) != 0:
                shared_pos = tl.where(v3, pos3, tl.where(v2, pos2, tl.where(v1, pos1, pos0)))
                compat = (
                    ((~v0) | (pos0 == shared_pos))
                    & ((~v1) | (pos1 == shared_pos))
                    & ((~v2) | (pos2 == shared_pos))
                    & ((~v3) | (pos3 == shared_pos))
                )
                if tl.min(compat.to(tl.int32), axis=0) == 1:
                    slot = tl.load(
                        REQ_TO_TOKEN + req0 * req_stride + tl.where(valid_any, shared_pos, 0),
                        mask=valid_any,
                        other=0,
                    ).to(tl.int64)
                    kv_row = slot * HEADS_KV + kvh
                    k_lo, k_hi = _load_fp4_rows(KC, KS, kv_row, valid_any, HALF)
                    v_lo, v_hi = _load_fp4_rows(VC, VS, kv_row, valid_any, HALF)
                    row_valid = tl.where(
                        sub_row[:, None] == 0,
                        v0[None, :],
                        tl.where(
                            sub_row[:, None] == 1,
                            v1[None, :],
                            tl.where(sub_row[:, None] == 2, v2[None, :], v3[None, :]),
                        ),
                    )
                    m_i, l_i, acc_even, acc_odd = _qsa_tile_update(
                        q_even,
                        q_odd,
                        k_lo,
                        k_hi,
                        v_lo,
                        v_hi,
                        row_valid,
                        scale,
                        m_i,
                        l_i,
                        acc_even,
                        acc_odd,
                    )
                else:
                    for sr in tl.static_range(0, 4):
                        sr_mask = sub_row == sr
                        pos_sr = tl.where(
                            sr == 0,
                            pos0,
                            tl.where(sr == 1, pos1, tl.where(sr == 2, pos2, pos3)),
                        )
                        v_sr = tl.where(
                            sr == 0,
                            v0,
                            tl.where(sr == 1, v1, tl.where(sr == 2, v2, v3)),
                        )
                        if tl.max(v_sr.to(tl.int32), axis=0) != 0:
                            slot_sr = tl.load(
                                REQ_TO_TOKEN + req0 * req_stride + tl.where(v_sr, pos_sr, 0),
                                mask=v_sr,
                                other=0,
                            ).to(tl.int64)
                            kv_row_sr = slot_sr * HEADS_KV + kvh
                            k_lo, k_hi = _load_fp4_rows(KC, KS, kv_row_sr, v_sr, HALF)
                            v_lo, v_hi = _load_fp4_rows(VC, VS, kv_row_sr, v_sr, HALF)
                            m_n, l_n, ae_n, ao_n = _qsa_tile_update(
                                q_even,
                                q_odd,
                                k_lo,
                                k_hi,
                                v_lo,
                                v_hi,
                                v_sr[None, :],
                                scale,
                                m_i,
                                l_i,
                                acc_even,
                                acc_odd,
                            )
                            m_i = tl.where(sr_mask, m_n, m_i)
                            l_i = tl.where(sr_mask, l_n, l_i)
                            acc_even = tl.where(sr_mask[:, None], ae_n, acc_even)
                            acc_odd = tl.where(sr_mask[:, None], ao_n, acc_odd)

        slot_out = ((r0 + sub_row) * heads_q + (kvh * GROUP + local_g)) * num_splits_i64 + split
        tl.store(M_OUT + slot_out, m_i)
        tl.store(L_OUT + slot_out, l_i)
        acc_full = tl.interleave(acc_even, acc_odd)
        tl.store(ACC_OUT + slot_out[:, None] * D + tl.arange(0, D)[None, :], acc_full)
    else:
        g16 = tl.arange(0, 16)
        gmask = (g16 < GROUP)[:, None]
        dims = tl.arange(0, D)
        for sr in range(4):
            cur_r = r0 + sr
            if cur_r < rows:
                cur_req = tl.load(ROW_REQ + cur_r).to(tl.int64)
                cur_len = tl.load(SEQ_LENS + cur_r)
                q_ptr = Q + cur_r * stride_q_row + (kvh * GROUP + g16)[:, None] * D
                q_even = tl.load(q_ptr + 2 * half[None, :], mask=gmask, other=0.0)
                q_odd = tl.load(q_ptr + 2 * half[None, :] + 1, mask=gmask, other=0.0)
                m_i = tl.full((16,), float("-inf"), tl.float32)
                l_i = tl.zeros((16,), tl.float32)
                acc_even = tl.zeros((16, HALF), tl.float32)
                acc_odd = tl.zeros((16, HALF), tl.float32)
                for tile_idx in range(tile_start, tile_end):
                    cols = tile_idx * BLOCK_N + tl.arange(0, BLOCK_N)
                    pos = tl.load(IDX + cur_r * idx_stride + cols, mask=cols < topk, other=-1)
                    valid = (pos >= 0) & (pos < cur_len)
                    if tl.max(valid.to(tl.int32), axis=0) != 0:
                        slot = tl.load(
                            REQ_TO_TOKEN + cur_req * req_stride + tl.where(valid, pos, 0),
                            mask=valid,
                            other=0,
                        ).to(tl.int64)
                        kv_row = slot * HEADS_KV + kvh
                        k_lo, k_hi = _load_fp4_rows(KC, KS, kv_row, valid, HALF)
                        v_lo, v_hi = _load_fp4_rows(VC, VS, kv_row, valid, HALF)
                        m_i, l_i, acc_even, acc_odd = _qsa_tile_update(
                            q_even,
                            q_odd,
                            k_lo,
                            k_hi,
                            v_lo,
                            v_hi,
                            valid[None, :],
                            scale,
                            m_i,
                            l_i,
                            acc_even,
                            acc_odd,
                        )
                slot_out = (cur_r * heads_q + (kvh * GROUP + g16)) * num_splits_i64 + split
                tl.store(M_OUT + slot_out, m_i, mask=g16 < GROUP)
                tl.store(L_OUT + slot_out, l_i, mask=g16 < GROUP)
                acc_full = tl.interleave(acc_even, acc_odd)
                tl.store(ACC_OUT + slot_out[:, None] * D + dims[None, :], acc_full, mask=gmask)


_MAX_PACK_SPLITS = 8


def _resolve_pack4_splits(
    rows: int,
    heads_kv: int,
    num_tiles: int,
    num_sms: int,
    adaptive_splits: int = 0,
    min_auto_rows: int = 240,
) -> int:
    """Choose split-K count (2..8) for mid-batch pack4 when single-pass pack4 under-fills SMs."""
    if rows < min_auto_rows or heads_kv <= 0 or num_tiles < 2 or num_sms <= 0:
        return 0
    num_quads = (rows + 3) // 4
    base_ctas = num_quads * heads_kv
    target_ctas = 2 * num_sms
    if base_ctas <= 0 or base_ctas >= target_ctas:
        return 0
    max_splits = min(num_tiles, _MAX_PACK_SPLITS)
    if max_splits < 2:
        return 0
    min_needed = max(2, (target_ctas + base_ctas - 1) // base_ctas)
    if min_needed <= adaptive_splits <= max_splits:
        return adaptive_splits
    return min(max_splits, min_needed)


@triton.jit
def _qsa_fp4_merge_kernel(
    M_OUT,
    L_OUT,
    ACC_OUT,
    OUT,
    num_splits,
    D: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
):
    rh = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, SPLITS_PAD)
    dims = tl.arange(0, D)
    smask = s < num_splits
    m = tl.load(M_OUT + rh * num_splits + s, mask=smask, other=float("-inf"))
    l = tl.load(L_OUT + rh * num_splits + s, mask=smask, other=0.0)
    m_max = tl.max(m, axis=0)
    m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)
    w = tl.where(smask, tl.exp(m - m_safe), 0.0)
    acc = tl.load(
        ACC_OUT + (rh * num_splits + s)[:, None] * D + dims[None, :],
        mask=smask[:, None],
        other=0.0,
    )
    total = tl.sum(w * l, axis=0)
    out = tl.sum(w[:, None] * acc, axis=0) / tl.where(total > 0, total, 1.0)
    tl.store(OUT + rh * D + dims, out.to(OUT.dtype.element_ty))


def qsa_fp4_sparse_decode(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scales: torch.Tensor | None,
    v_scales: torch.Tensor | None,
    req_to_token: torch.Tensor,
    row_requests: torch.Tensor,
    topk_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    batch_invariant: bool = False,
    rows_per_req: int = 1,
) -> torch.Tensor:
    """q [rows, heads_q, D] BF16; an FP4 pool as codes [slots, heads_kv, D/2] uint8
    with scales [slots, heads_kv, D/16] E4M3 bytes, or a BF16 pool [slots, heads_kv,
    D] or HND [pages, heads_kv, page, D] with scales None; topk_indices [rows, topk] int32 logical positions.
    Returns [rows, heads_q, D] in q's dtype. batch_invariant fixes the split size
    so a row's result does not depend on how many rows share the launch."""
    if q.dtype != torch.bfloat16:
        raise ValueError(f"qsa_fp4_sparse_decode needs BF16 queries, got {q.dtype}")
    fp4 = k_scales is not None
    rows, heads_q, dim = q.shape
    hnd = k_codes.dim() == 4
    if hnd and fp4:
        raise ValueError("an FP4 pool must be [slots, heads_kv, D/2]")
    heads_kv = k_codes.shape[1]
    page = k_codes.shape[2] if hnd else 0
    group = heads_q // heads_kv
    topk = topk_indices.shape[1]
    if topk == 0:
        return torch.zeros_like(q)
    out = torch.empty_like(q)
    if rows == 0:
        return out

    group_pad = max(16, triton.next_power_of_2(group))
    use_high_batch = rows >= 16 and not batch_invariant
    if use_high_batch:
        block_n = 64 if fp4 else 32
        num_sms = _device_sm_count(q.device.index if q.device.index is not None else 0)
        num_tiles = triton.cdiv(topk, block_n)
        pack = 1
        if rows_per_req > 1:
            pack = (
                4
                if rows_per_req % 4 == 0
                else (3 if rows_per_req % 3 == 0 else (2 if rows_per_req % 2 == 0 else 1))
            )
        if (
            fp4
            and page == 0
            and pack > 1
            and group in (4, 8)
            and triton.cdiv(rows, pack) * heads_kv >= 2 * num_sms
        ):
            pack_pad = max(triton.next_power_of_2(pack), 16 // group)
            _qsa_fp4_packed_single_pass_kernel[(triton.cdiv(rows, pack), heads_kv)](
                q,
                k_codes,
                v_codes,
                k_scales,
                v_scales,
                req_to_token,
                row_requests,
                topk_indices,
                seq_lens,
                out,
                scale,
                q.stride(0),
                out.stride(0),
                req_to_token.stride(0),
                topk_indices.stride(0),
                rows,
                topk,
                num_tiles,
                HEADS_KV=heads_kv,
                GROUP=group,
                D=dim,
                BLOCK_N=block_n,
                PACK=pack,
                PACK_PAD=pack_pad,
                num_warps=4,
                num_stages=1,
            )
            return out
        num_splits = _adaptive_num_splits(rows, heads_kv, num_tiles, num_sms)
        if fp4 and page == 0 and pack == 4 and group == 8:
            pack_splits = _resolve_pack4_splits(
                rows, heads_kv, num_tiles, num_sms, adaptive_splits=num_splits
            )
            if pack_splits >= 2:
                num_quads = triton.cdiv(rows, 4)
                m = torch.empty(
                    (rows * heads_q * pack_splits,), dtype=torch.float32, device=q.device
                )
                l = torch.empty_like(m)
                acc = torch.empty(
                    (rows * heads_q * pack_splits, dim),
                    dtype=torch.float32,
                    device=q.device,
                )
                _qsa_fp4_pack4_split_kernel[(num_quads, heads_kv, pack_splits)](
                    q,
                    k_codes,
                    v_codes,
                    k_scales,
                    v_scales,
                    req_to_token,
                    row_requests,
                    topk_indices,
                    seq_lens,
                    m,
                    l,
                    acc,
                    scale,
                    q.stride(0),
                    req_to_token.stride(0),
                    topk_indices.stride(0),
                    rows,
                    topk,
                    num_tiles,
                    pack_splits,
                    HEADS_KV=heads_kv,
                    GROUP=group,
                    D=dim,
                    BLOCK_N=block_n,
                    num_warps=4,
                    num_stages=1,
                )
                _qsa_fp4_merge_kernel[(rows * heads_q,)](
                    m,
                    l,
                    acc,
                    out,
                    pack_splits,
                    D=dim,
                    SPLITS_PAD=triton.next_power_of_2(pack_splits),
                    num_warps=4,
                )
                return out
        if num_splits == 1:
            _qsa_fp4_high_batch_kernel[(rows, heads_kv)](
                q,
                k_codes,
                v_codes,
                k_scales if fp4 else k_codes,
                v_scales if fp4 else v_codes,
                req_to_token,
                row_requests,
                topk_indices,
                seq_lens,
                out,
                out,
                out,
                out,
                scale,
                q.stride(0),
                out.stride(0),
                req_to_token.stride(0),
                topk_indices.stride(0),
                topk,
                num_tiles,
                1,
                HEADS_KV=heads_kv,
                GROUP=group,
                GROUP_PAD=group_pad,
                D=dim,
                BLOCK_N=block_n,
                FP4=fp4,
                PAGE=page,
                SINGLE_PASS=True,
                num_warps=4,
                num_stages=1,
            )
            return out
    else:
        chunk, block_n = _tiling(rows, fp4, batch_invariant)
        num_splits = triton.cdiv(topk, chunk)

    m = torch.empty(
        (rows * heads_q * num_splits,), dtype=torch.float32, device=q.device
    )
    l = torch.empty_like(m)
    acc = torch.empty(
        (rows * heads_q * num_splits, dim), dtype=torch.float32, device=q.device
    )
    if use_high_batch:
        _qsa_fp4_high_batch_kernel[(rows, heads_kv, num_splits)](
            q,
            k_codes,
            v_codes,
            k_scales if fp4 else k_codes,
            v_scales if fp4 else v_codes,
            req_to_token,
            row_requests,
            topk_indices,
            seq_lens,
            m,
            l,
            acc,
            out,
            scale,
            q.stride(0),
            out.stride(0),
            req_to_token.stride(0),
            topk_indices.stride(0),
            topk,
            num_tiles,
            num_splits,
            HEADS_KV=heads_kv,
            GROUP=group,
            GROUP_PAD=group_pad,
            D=dim,
            BLOCK_N=block_n,
            FP4=fp4,
            PAGE=page,
            SINGLE_PASS=False,
            num_warps=4,
            num_stages=1,
        )
    else:
        _qsa_fp4_split_kernel[(rows, heads_kv, num_splits)](
            q,
            k_codes,
            v_codes,
            k_scales if fp4 else k_codes,
            v_scales if fp4 else v_codes,
            req_to_token,
            row_requests,
            topk_indices,
            seq_lens,
            m,
            l,
            acc,
            scale,
            q.stride(0),
            req_to_token.stride(0),
            topk_indices.stride(0),
            topk,
            num_splits,
            HEADS_KV=heads_kv,
            GROUP=group,
            GROUP_PAD=group_pad,
            D=dim,
            CHUNK=chunk,
            BLOCK_N=block_n,
            FP4=fp4,
            PAGE=page,
            num_warps=4,
        )
    _qsa_fp4_merge_kernel[(rows * heads_q,)](
        m,
        l,
        acc,
        out,
        num_splits,
        D=dim,
        SPLITS_PAD=triton.next_power_of_2(num_splits),
        num_warps=4,
    )
    return out
