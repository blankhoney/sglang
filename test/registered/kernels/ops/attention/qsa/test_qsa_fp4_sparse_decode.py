# SPDX-License-Identifier: Apache-2.0
"""Accuracy, determinism, and CUDA graph tests for in-place QSA sparse decode."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.qsa_fp4_sparse_decode import qsa_fp4_sparse_decode
from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequantize_compressed_kv_fp4,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)),
    reason="SM120 required",
)

HQ, HKV, D, TOPK, CTX = 16, 2, 256, 2051, 4096


def _setup(rows, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    slots = CTX + 64
    codes = [
        torch.randint(
            0,
            256,
            (slots, HKV, D // 2),
            dtype=torch.uint8,
            device="cuda",
            generator=gen,
        )
        for _ in range(2)
    ]
    scales = [
        (torch.rand(slots, HKV, D // 16, device="cuda", generator=gen) * 0.05 + 0.01)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        for _ in range(2)
    ]
    # Two requests with different slot mappings, alternating across the rows, so a
    # row that read another request's KV would miss the reference.
    req_to_token = torch.stack(
        [torch.randperm(slots, device="cuda", generator=gen)[:CTX] for _ in range(2)]
    ).to(torch.int32)
    row_req = (torch.arange(rows, device="cuda") + 1).remainder(2).to(torch.int32)
    seq = torch.full(
        (rows,), CTX - rows, dtype=torch.int32, device="cuda"
    ) + torch.arange(rows, dtype=torch.int32, device="cuda")
    idx = torch.full((rows, TOPK), -1, dtype=torch.int32, device="cuda")
    for r in range(rows):
        # Rows keep a shrinking valid prefix, and the last entry of row 0 is past its length.
        n = min(TOPK - 3 * (r % 64), int(seq[r]))
        idx[r, :n] = torch.sort(
            torch.randperm(int(seq[r]), device="cuda", generator=gen)[:n]
        )[0].to(torch.int32)
    idx[0, -1] = int(seq[0]) + 1
    q = torch.randn(rows, HQ, D, device="cuda", generator=gen).to(torch.bfloat16)
    return q, codes, scales, req_to_token, row_req, seq, idx


def _to_hnd(pool, page=64):
    # SGLANG_USE_HND_KVCACHE layout [pages, heads_kv, page, D] of a token-major pool.
    slots, heads, dim = pool.shape
    return pool.view(slots // page, page, heads, dim).transpose(1, 2).contiguous()


def _reference(q, k, v, req_to_token, row_req, seq, idx):
    rows = q.shape[0]
    out = torch.empty(rows, HQ, D, device="cuda")
    for r in range(rows):
        pos = idx[r][(idx[r] >= 0) & (idx[r] < seq[r])].long()
        sl = req_to_token[int(row_req[r]), pos].long()
        kr, vr = k[sl].float(), v[sl].float()
        for h in range(HQ):
            s = (q[r, h].float() @ kr[:, h // (HQ // HKV)].T) * D**-0.5
            out[r, h] = torch.softmax(s, -1) @ vr[:, h // (HQ // HKV)]
    return out


# FP4 and BF16 pools at the NEXTN (4) and DFlash (8) verify widths; the gather +
# FlashInfer XQA path it replaces is 0.42-0.45% off the same reference.
@pytest.mark.parametrize("pool", ["fp4", "bf16", "bf16_hnd"])
@pytest.mark.parametrize("rows", [1, 4, 8])
@torch.inference_mode()
def test_qsa_sparse_decode_matches_reference(pool, rows):
    q, (kc, vc), (ks, vs), req_to_token, row_req, seq, idx = _setup(rows, seed=rows)
    kb, vb = dequantize_compressed_kv_fp4(kc, ks), dequantize_compressed_kv_fp4(vc, vs)
    if pool == "fp4":
        args = (q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5)
    else:
        kp, vp = (_to_hnd(kb), _to_hnd(vb)) if pool == "bf16_hnd" else (kb, vb)
        args = (q, kp, vp, None, None, req_to_token, row_req, idx, seq, D**-0.5)
    out = qsa_fp4_sparse_decode(*args)
    ref = _reference(q, kb, vb, req_to_token, row_req, seq, idx)
    assert (out.float() - ref).abs().max() <= 6e-3 * ref.abs().max()
    assert torch.equal(qsa_fp4_sparse_decode(*args), out)


# A row's result must not change when other rows push the launch past the
# wider-split threshold.
@torch.inference_mode()
def test_qsa_sparse_decode_batch_invariant():
    q, (kc, vc), (ks, vs), req_to_token, row_req, seq, idx = _setup(8, seed=7)

    def run(rows, batch_invariant):
        return qsa_fp4_sparse_decode(
            q[:rows],
            kc,
            vc,
            ks,
            vs,
            req_to_token,
            row_req[:rows],
            idx[:rows],
            seq[:rows],
            D**-0.5,
            batch_invariant=batch_invariant,
        )

    assert torch.equal(run(4, True), run(8, True)[:4])
    assert not torch.equal(run(4, False), run(8, False)[:4])


@torch.inference_mode()
def test_qsa_sparse_decode_cuda_graph():
    q, (kc, vc), (ks, vs), req_to_token, row_req, seq, idx = _setup(8, seed=42)
    args = (q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5)
    expected = qsa_fp4_sparse_decode(*args)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = qsa_fp4_sparse_decode(*args)
    g.replay()
    assert torch.equal(captured, expected)



@pytest.mark.parametrize("pool", ["fp4", "bf16", "bf16_hnd"])
@pytest.mark.parametrize("rows", [16, 64, 256, 600, 1024])
@torch.inference_mode()
def test_qsa_high_batch_adaptive_and_single_pass(pool, rows):
    q, (kc, vc), (ks, vs), req_to_token, row_req, seq, idx = _setup(rows, seed=rows + 17)
    idx[0].fill_(-1)
    idx[1].fill_(-1)
    idx[1, -1] = int(seq[1]) - 1
    kb, vb = dequantize_compressed_kv_fp4(kc, ks), dequantize_compressed_kv_fp4(vc, vs)
    if pool == "fp4":
        args = (q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5)
    else:
        kp, vp = (_to_hnd(kb), _to_hnd(vb)) if pool == "bf16_hnd" else (kb, vb)
        args = (q, kp, vp, None, None, req_to_token, row_req, idx, seq, D**-0.5)
    out = qsa_fp4_sparse_decode(*args)
    assert torch.isfinite(out).all()
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    sample = sorted({1, 2, rows // 2, rows - 1})
    ref = _reference(q[sample], kb, vb, req_to_token, row_req[sample], seq[sample], idx[sample])
    assert (out[sample].float() - ref).abs().max() <= 6e-3 * ref.abs().max()
    assert torch.equal(qsa_fp4_sparse_decode(*args), out)


@torch.inference_mode()
def test_qsa_fp4_batch_invariant_across_high_batch():
    q, (kc, vc), (ks, vs), req_to_token, row_req, seq, idx = _setup(600, seed=19)
    r4 = qsa_fp4_sparse_decode(
        q[:4], kc, vc, ks, vs, req_to_token, row_req[:4], idx[:4], seq[:4], D**-0.5, batch_invariant=True
    )
    r600 = qsa_fp4_sparse_decode(
        q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5, batch_invariant=True
    )
    assert torch.equal(r4, r600[:4])


@torch.inference_mode()
def test_qsa_fp4_single_pass_cuda_graph_replay():
    q, (kc, vc), (ks, vs), req_to_token, row_req, seq, idx = _setup(600, seed=29)
    args = (q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5)
    _ = qsa_fp4_sparse_decode(*args)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = qsa_fp4_sparse_decode(*args)
    q.mul_(0.5)
    seq.clamp_max_(1024)
    g.replay()
    expected = qsa_fp4_sparse_decode(*args)
    assert torch.equal(captured, expected)



@pytest.mark.parametrize("rows_per_req", [2, 3, 4])
@torch.inference_mode()
def test_qsa_fp4_packed_verify_rows_exact(rows_per_req):
    rows = 384 * rows_per_req
    q, (kc, vc), (ks, vs), req_to_token, _, seq, idx = _setup(rows, seed=40 + rows_per_req)
    # _setup allocates 2 request slots in req_to_token; alternate every pack to stay in bounds.
    row_req = ((torch.arange(rows, device="cuda") // rows_per_req) % 2).to(torch.int32)
    # Share identical indices across each pack so the shared-KV fast path is exercised.
    base_idx = idx[0::rows_per_req].repeat_interleave(rows_per_req, dim=0)
    idx.copy_(base_idx)
    # Inject an all-invalid row, a single-token row, a divergent tile, and a mixed-request pack.
    idx[0].fill_(-1)
    idx[1].fill_(-1)
    idx[1, -1] = int(seq[1]) - 1
    idx[rows_per_req + 1, 0] = (idx[rows_per_req, 0] + 1) % int(seq[rows_per_req + 1])
    row_req[-1] = 1 - row_req[-2]
    out = qsa_fp4_sparse_decode(
        q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5, rows_per_req=rows_per_req
    )
    ref_single = qsa_fp4_sparse_decode(
        q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5, rows_per_req=1
    )
    assert torch.isfinite(out).all()
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    row_err = (out.float() - ref_single.float()).abs().amax(dim=(1, 2))
    row_scale = ref_single.float().abs().amax(dim=(1, 2)).clamp_min(1e-3)
    assert (row_err / row_scale).max() < 2e-2


def test_qsa_fp4_resolve_pack4_splits_cpu():
    from sglang.kernels.ops.attention.qsa_fp4_sparse_decode import _resolve_pack4_splits

    # Below min_auto_rows (240) or already saturating single-pass pack4 -> 0.
    assert _resolve_pack4_splits(120, 2, 33, 188) == 0
    assert _resolve_pack4_splits(240, 2, 33, 188) >= 2
    assert _resolve_pack4_splits(480, 2, 33, 188) >= 2
    assert _resolve_pack4_splits(1536, 2, 33, 188) == 0
    assert _resolve_pack4_splits(240, 2, 1, 188) == 0


@pytest.mark.parametrize("rows,rows_per_req", [(240, 8), (320, 16), (480, 8), (240, 10)])
@torch.inference_mode()
def test_qsa_fp4_pack4_splitk_exact_and_cuda_graph(rows, rows_per_req):
    q, (kc, vc), (ks, vs), req_to_token, _, seq, idx = _setup(rows, seed=70 + rows + rows_per_req)
    row_req = ((torch.arange(rows, device="cuda") // rows_per_req) % 2).to(torch.int32)
    base_idx = idx[0::rows_per_req].repeat_interleave(rows_per_req, dim=0)
    idx.copy_(base_idx)
    idx[0].fill_(-1)
    idx[5, 0] = (idx[4, 0] + 1) % int(seq[5])
    row_req[-1] = 1 - row_req[-2]
    out = qsa_fp4_sparse_decode(
        q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5, rows_per_req=rows_per_req
    )
    ref = qsa_fp4_sparse_decode(
        q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5, rows_per_req=1
    )
    assert torch.isfinite(out).all()
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    row_err = (out.float() - ref.float()).abs().amax(dim=(1, 2))
    row_scale = ref.float().abs().amax(dim=(1, 2)).clamp_min(1e-3)
    assert (row_err / row_scale).max() < 2e-2
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = qsa_fp4_sparse_decode(
            q, kc, vc, ks, vs, req_to_token, row_req, idx, seq, D**-0.5, rows_per_req=rows_per_req
        )
    g.replay()
    assert torch.equal(captured, out)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
