"""CUDA conv for GDN target-verify draft windows (width 3, 4, and 8) and lazy conv commit."""

import random
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.kernels.ops.mamba.gdn_verify_conv import (
    gdn_verify_conv,
    gdn_verify_conv_supported,
    gdn_verify_conv_window,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

DEVICE = "cuda"
SLOTS = 16


def _case(seed, dim, rows, index_dtype, draft=4, pad_row=None):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, device=DEVICE, generator=gen) * scale).to(
            torch.bfloat16
        )

    T = rows * draft
    proj = rand(T, dim + 136)
    slots = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(seed))[:rows]
    if pad_row is not None:
        slots[pad_row] = -1
    window = torch.zeros(rows + 1, dim, draft + 2, dtype=torch.bfloat16, device=DEVICE)
    return dict(
        x=proj[:, :dim],
        conv_states=rand(SLOTS, dim, 3),
        weight=rand(dim, 4, scale=0.4),
        window=window,
        conv_state_indices=slots.to(index_dtype).to(DEVICE),
        window_indices=torch.arange(rows, dtype=index_dtype, device=DEVICE),
    )


def _window_view(window, draft=4):
    rows, dim, cols = window.shape
    return window.as_strided((rows, draft, dim, 3), (window.stride(0), 1, cols, 1))


def _clone(case):
    out = dict(case)
    out["conv_states"] = case["conv_states"].clone()
    out["window"] = case["window"].clone()
    return out


def _triton(case, draft=4):
    rows = case["conv_state_indices"].shape[0]
    x = case["x"].view(rows, draft, -1).transpose(1, 2)
    out = causal_conv1d_update(
        x,
        case["conv_states"],
        case["weight"],
        None,
        "silu",
        conv_state_indices=case["conv_state_indices"],
        intermediate_conv_window=_window_view(case["window"], draft),
        intermediate_state_indices=case["window_indices"],
    )
    torch.cuda.synchronize()
    return out.transpose(1, 2).reshape(rows * draft, -1)


def _cuda(case, draft=4):
    out = gdn_verify_conv(**case, draft_token_num=draft)
    torch.cuda.synchronize()
    return out


def _bits(t):
    return t.view(torch.int16)


@unittest.skipIf(
    not torch.cuda.is_available() or torch.version.hip is not None,
    "the verify conv is a CUDA kernel",
)
class TestGdnVerifyConvCuda(CustomTestCase):
    def test_matches_triton_conv(self):
        for draft in (3, 4, 5, 6, 8, 10, 12, 16):
            for dim in (8192, 1288):
                for index_dtype in (torch.int32, torch.int64):
                    for rows in (1, 5, 13):
                        with self.subTest(
                            draft=draft, dim=dim, index_dtype=index_dtype, rows=rows
                        ):
                            case = _case(rows, dim, rows, index_dtype, draft=draft)
                            triton_case, cuda_case = _clone(case), _clone(case)
                            want = _triton(triton_case, draft=draft)
                            got = _cuda(cuda_case, draft=draft)
                            self.assertTrue(torch.equal(_bits(got), _bits(want)))
                            self.assertTrue(
                                torch.equal(
                                    _bits(cuda_case["window"]),
                                    _bits(triton_case["window"]),
                                )
                            )
                            self.assertTrue(
                                torch.equal(
                                    _bits(cuda_case["conv_states"]),
                                    _bits(triton_case["conv_states"]),
                                )
                            )

    def test_pad_rows_are_left_alone(self):
        for draft in (3, 4, 5, 6, 8, 10, 12, 16):
            with self.subTest(draft=draft):
                case = _case(7, 1288, 6, torch.int64, draft=draft, pad_row=2)
                triton_case, cuda_case = _clone(case), _clone(case)
                want = _triton(triton_case, draft=draft)
                got = _cuda(cuda_case, draft=draft)
                for r in range(6):
                    if r == 2:
                        continue
                    rows = slice(r * draft, (r + 1) * draft)
                    self.assertTrue(torch.equal(_bits(got[rows]), _bits(want[rows])))
                self.assertTrue(
                    torch.equal(
                        _bits(cuda_case["window"]), _bits(triton_case["window"])
                    )
                )
                self.assertTrue(
                    torch.equal(
                        _bits(cuda_case["conv_states"]),
                        _bits(triton_case["conv_states"]),
                    )
                )
                self.assertFalse(cuda_case["window"][2].any().item())

    def test_cuda_graph_replay(self):
        for draft in (3, 4, 5, 6, 8, 10, 12, 16):
            with self.subTest(draft=draft):
                case = _case(3, 8192, 9, torch.int32, draft=draft)
                eager_case = _clone(case)
                eager = _cuda(eager_case, draft=draft)
                captured = _clone(case)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = gdn_verify_conv(**captured, draft_token_num=draft)
                captured["conv_states"].copy_(case["conv_states"])
                captured["window"].zero_()
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(_bits(out), _bits(eager)))
                self.assertTrue(
                    torch.equal(_bits(captured["window"]), _bits(eager_case["window"]))
                )
                self.assertTrue(
                    torch.equal(
                        _bits(captured["conv_states"]),
                        _bits(eager_case["conv_states"]),
                    )
                )

    def test_layout_gate(self):
        for draft in (3, 4, 5, 6, 8, 10, 12, 16):
            with self.subTest(draft=draft):
                case = _case(0, 1288, 4, torch.int32, draft=draft)
                view = _window_view(case["window"], draft=draft)
                window = gdn_verify_conv_window(view)
                self.assertIsNotNone(window)
                self.assertEqual(window.data_ptr(), case["window"].data_ptr())
                self.assertEqual(window.stride(), case["window"].stride())

                def ok(**override):
                    args = dict(
                        x=case["x"],
                        conv_states=case["conv_states"],
                        weight=case["weight"],
                        bias=None,
                        activation="silu",
                        window=window,
                        draft_token_num=draft,
                        retrieve_next_token=None,
                        conv_state_indices=case["conv_state_indices"],
                        window_indices=case["window_indices"],
                    )
                    args.update(override)
                    return gdn_verify_conv_supported(**args)

                self.assertTrue(ok())
                self.assertFalse(ok(bias=case["weight"][:, 0]))
                self.assertFalse(ok(activation=None))
                self.assertFalse(ok(draft_token_num=7))
                self.assertFalse(ok(retrieve_next_token=case["window_indices"]))
                self.assertFalse(ok(weight=case["weight"].float()))
                self.assertIsNone(
                    gdn_verify_conv_window(
                        torch.zeros(4, draft, 1288, 3, device=DEVICE)
                    )
                )

    def test_lazy_conv_commit_entry_points_drain_slot_reuse_and_cuda_graph(self):
        from unittest.mock import patch

        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
            commit_conv_step,
            commit_gdn_replayssm_after_verify,
        )
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            fused_conv_window_scatter_with_mask,
        )
        from sglang.srt.mem_cache.memory_pool import MambaPool

        batch, dim, layers = 16, 1288, 2
        for draft in (3, 4, 5, 6, 8, 10, 12, 16):
            with self.subTest(draft=draft):
                gen = torch.Generator(device=DEVICE).manual_seed(11 + draft)
                x = torch.randn(
                    layers,
                    batch * draft,
                    dim,
                    device=DEVICE,
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                w = torch.randn(
                    layers, dim, 4, device=DEVICE, dtype=torch.bfloat16, generator=gen
                )
                eager_state = torch.randn(
                    layers,
                    batch,
                    dim,
                    3,
                    device=DEVICE,
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                lazy_state = eager_state.clone()
                eager_win = torch.empty(
                    layers,
                    batch + 1,
                    dim,
                    draft + 2,
                    device=DEVICE,
                    dtype=torch.bfloat16,
                )
                lazy_win = torch.empty_like(eager_win)
                slots = torch.randperm(batch, device=DEVICE, dtype=torch.int32)
                units = torch.randperm(batch, device=DEVICE, dtype=torch.int32)
                positions = torch.arange(batch, device=DEVICE, dtype=torch.int32)
                steps = slots % draft

                pool = MambaPool.__new__(MambaPool)
                pool.replayssm_spec_write_pos = torch.zeros(
                    (batch + 1,), device=DEVICE, dtype=torch.int32
                )
                pool.replayssm_conv_fallback_step = False
                pool.replayssm_conv_pending_step = None
                pool.replayssm_conv_pending_slot = None
                pool.enable_lazy_conv_commit()
                lazy_view = lazy_win.unfold(-1, 3, 1).transpose(2, 3)
                pool.mamba_cache = SimpleNamespace(
                    conv=[lazy_state],
                    intermediate_conv_window=[lazy_view],
                    temporal=torch.empty(
                        (layers, batch, 4, 16, 16), device=DEVICE, dtype=torch.bfloat16
                    ),
                    replayssm_d=torch.empty(
                        (layers, batch, 4, 8, 16), device=DEVICE, dtype=torch.bfloat16
                    ),
                    replayssm_k=torch.empty(
                        (layers, batch, 4, 8, 16), device=DEVICE, dtype=torch.bfloat16
                    ),
                    replayssm_g=None,
                    replayssm_rawv=None,
                    replayssm_rawk=None,
                )
                pool.get_speculative_mamba2_params_all_layers = lambda: pool.mamba_cache
                runner = SimpleNamespace(
                    server_args=SimpleNamespace(disable_radix_cache=True)
                )

                def run_eager():
                    outs = [
                        gdn_verify_conv(
                            a, b, c, v, slots, positions, draft_token_num=draft
                        )
                        for a, b, c, v in zip(x, eager_state, w, eager_win)
                    ]
                    fused_conv_window_scatter_with_mask(
                        eager_state,
                        eager_win.unfold(-1, 3, 1).transpose(2, 3),
                        slots,
                        steps,
                        positions,
                    )
                    return outs

                def run_lazy(defer=True):
                    outs = [
                        gdn_verify_conv(
                            a,
                            b,
                            c,
                            v,
                            slots,
                            units,
                            draft_token_num=draft,
                            pending_step=pool.replayssm_conv_pending_step,
                        )
                        for a, b, c, v in zip(x, lazy_state, w, lazy_win)
                    ]
                    opts = pool.lazy_conv_commit_options(runner, None, width=draft)
                    if not defer:
                        opts["defer_conv"] = False
                    with (
                        patch(
                            "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode.commit_gdn_replayssm_spec"
                        ),
                        patch(
                            "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode.commit_gdn_replayssm_circular"
                        ),
                    ):
                        commit_gdn_replayssm_after_verify(
                            spec_state=pool.mamba_cache,
                            write_pos=pool.replayssm_spec_write_pos,
                            cache_base=pool.replayssm_spec_write_pos,
                            is_flush=pool.replayssm_spec_write_pos,
                            state_batch_indices=slots,
                            replay_indices=units,
                            accept_lens=steps + 1,
                            last_correct_step_indices=steps,
                            fold_every_commit=True,
                            **opts,
                        )
                    return outs

                # Multi-step reordered deferred verify matches eager bit-for-bit.
                for _ in range(3):
                    for a, b in zip(run_eager(), run_lazy(defer=True)):
                        self.assertTrue(torch.equal(_bits(a), _bits(b)))
                    self.assertTrue(
                        torch.equal(
                            _bits(eager_win[:, :batch]), _bits(lazy_win[:, units])
                        )
                    )
                    units = units.roll(1)
                    slots = slots.roll(1)
                    steps = (steps + 1) % draft
                    x.normal_(generator=gen)

                # drain_all_pending_conv() (used by get_cpu_copy/copy_from) materializes exact state.
                pool.drain_all_pending_conv()
                self.assertTrue(torch.equal(_bits(eager_state), _bits(lazy_state)))
                self.assertTrue((pool.replayssm_conv_pending_step == -1).all().item())

                # Slot release / load_cpu_copy invalidation protects restored slots from stale drain.
                for a, b in zip(run_eager(), run_lazy(defer=True)):
                    self.assertTrue(torch.equal(_bits(a), _bits(b)))
                reuse_slot = slots[:2]
                fresh = torch.randn(
                    layers,
                    2,
                    dim,
                    3,
                    device=DEVICE,
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                pool.invalidate_pending_conv_slots(reuse_slot)
                eager_state[:, reuse_slot] = fresh
                lazy_state[:, reuse_slot] = fresh
                pool.drain_all_pending_conv()
                self.assertTrue(
                    torch.equal(_bits(lazy_state[:, reuse_slot]), _bits(fresh))
                )
                self.assertTrue(torch.equal(_bits(eager_state), _bits(lazy_state)))
                x.normal_(generator=gen)
                for a, b in zip(run_eager(), run_lazy(defer=False)):
                    self.assertTrue(torch.equal(_bits(a), _bits(b)))
                self.assertTrue(torch.equal(_bits(eager_state), _bits(lazy_state)))

                # CUDA graph capture + mutated replay of lazy conv + commit_conv_step.
                cg_state = eager_state.clone()
                cg_win = torch.empty_like(lazy_win)
                cg_pending = torch.full(
                    (batch + 1,), -1, device=DEVICE, dtype=torch.int32
                )
                cg_pslot = torch.full(
                    (batch + 1,), -1, device=DEVICE, dtype=torch.int32
                )
                # Warmup before capture.
                _ = gdn_verify_conv(
                    x[0],
                    cg_state[0],
                    w[0],
                    cg_win[0],
                    slots,
                    units,
                    draft_token_num=draft,
                    pending_step=cg_pending,
                )
                commit_conv_step(cg_pending, units, slots, steps, pending_slot=cg_pslot)
                cg_pending.fill_(-1)
                cg_pslot.fill_(-1)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    cg_out = gdn_verify_conv(
                        x[0],
                        cg_state[0],
                        w[0],
                        cg_win[0],
                        slots,
                        units,
                        draft_token_num=draft,
                        pending_step=cg_pending,
                    )
                    commit_conv_step(
                        cg_pending, units, slots, steps, pending_slot=cg_pslot
                    )
                cg_pending.fill_(-1)
                cg_pslot.fill_(-1)
                for _ in range(2):
                    x[0].normal_(generator=gen)
                    ref_out = gdn_verify_conv(
                        x[0],
                        eager_state[0],
                        w[0],
                        eager_win[0],
                        slots,
                        positions,
                        draft_token_num=draft,
                    )
                    fused_conv_window_scatter_with_mask(
                        eager_state[:1],
                        eager_win[:1].unfold(-1, 3, 1).transpose(2, 3),
                        slots,
                        steps,
                        positions,
                    )
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(_bits(cg_out), _bits(ref_out)))


class TestGdnVerifyConvBitPackingCpu(CustomTestCase):
    def test_bf16_history_packing_and_reordered_drain(self):
        def pack(a, b):
            return (a & 0xFFFF) | ((b & 0xFFFF) << 16)

        def halves(words):
            return [bits for word in words for bits in (word & 0xFFFF, word >> 16)]

        def select_history(win, off):
            u, j = halves(win), len(win) + off
            return [
                pack(u[off], u[off + 1]),
                pack(u[off + 2], u[j]),
                pack(u[j + 1], u[j + 2]),
            ]

        def pack_window(s, x):
            first = pack(s[0] >> 16, s[1])
            if len(x) % 2 == 1:
                half = (len(x) - 1) // 2
                return (
                    [first]
                    + [pack(x[2 * i], x[2 * i + 1]) for i in range(half)]
                    + [pack(x[-1], s[2]), pack(s[2] >> 16, x[0] >> 16)]
                    + [
                        pack(x[2 * i + 1] >> 16, x[2 * i + 2] >> 16)
                        for i in range(half)
                    ]
                )
            pairs = list(zip(x[::2], x[1::2]))
            return (
                [first]
                + [pack(a, b) for a, b in pairs]
                + [s[2]]
                + [pack(a >> 16, b >> 16) for a, b in pairs]
            )

        rng = random.Random(0)
        for draft in (3, 4, 5, 6, 7, 8, 10, 12, 16):
            slots = rng.sample(range(64), 64)
            state, ref, win, pending = {}, {}, {}, {}
            for step in range(32):
                for unit in rng.sample(range(64), 64 if step in (0, 31) else 47):
                    slot = slots[unit]
                    if step == 0 or rng.randrange(13) == 0:
                        state[slot] = [rng.getrandbits(32) for _ in range(3)]
                        ref[slot], pending[unit] = halves(state[slot]), -1
                    off, expected = pending[unit], ref[slot]
                    s = select_history(win[unit], off) if off >= 0 else state[slot]
                    self.assertEqual(halves(s), expected)
                    if step in (9, 20):
                        state[slot], pending[unit] = s, -1
                        a, b = halves([rng.getrandbits(32)])
                        ref[slot] = expected[1:3] + [a] + expected[4:] + [b]
                        state[slot] = [
                            pack(s[0] >> 16, s[1]),
                            pack(a, s[2]),
                            pack(s[2] >> 16, b),
                        ]
                        continue
                    x = [rng.getrandbits(32) for _ in range(draft)]
                    left = expected[1:3] + halves(x)[::2]
                    right = expected[4:] + halves(x)[1::2]
                    win[unit] = pack_window(s, x)
                    self.assertEqual(halves(win[unit]), left + right)
                    off = pending[unit] = rng.randint(1, draft) - 1
                    ref[slot] = left[off : off + 3] + right[off : off + 3]
                    self.assertEqual(halves(select_history(win[unit], off)), ref[slot])


if __name__ == "__main__":
    unittest.main()
