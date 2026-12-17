# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Unit tests for VeOmni generalized Zigzag CP (veomni.distributed.context_parallel.zigzag)."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from scripts.ci.accelerator.launch_plan import LaunchSpec
from veomni.distributed.context_parallel.zigzag import (
    ZigzagStats,
    build_exchange_splits,
    compute_chunk_causal_work,
    install_zigzag_indexer,
    pack_halves,
    should_rebalance,
    zigzag_plan,
    zigzag_select_by_ranges,
)
from veomni.distributed.context_parallel.zigzag import (
    parse_contiguous_query_runs as _parse_query_runs,
)


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@dataclass
class _DummyState:
    compression_ratio: int
    compressed_seq_ids: torch.Tensor | None = None
    compressed_valid: torch.Tensor | None = None
    topk_indices: torch.Tensor | None = None
    candidates: torch.Tensor | None = None


def test_parse_query_runs_handles_zigzag_unpacked_and_packed_halves():
    # Unpacked Zigzag rank 0: [0..5) and [15..20)
    pos = torch.tensor([[0, 1, 2, 3, 4, 15, 16, 17, 18, 19]], dtype=torch.long)
    runs = _parse_query_runs(pos, None, None, None, width=10)
    assert runs == [(0, 5, 0, 10, 0, 4), (5, 10, 0, 10, 15, 19)]

    # Packed Zigzag: doc 1 split into two non-contiguous halves + doc 2 + padding (0)
    seq = torch.tensor([[1, 1, 1, 2, 2, 1, 1, 1, 0, 0]], dtype=torch.long)
    pos_p = torch.tensor([[0, 1, 2, 10, 11, 20, 21, 22, 0, 0]], dtype=torch.long)
    cseq = torch.tensor([[1, 1, 1, 1, 1, 2, 2, 2, 0, 0]], dtype=torch.long)
    cval = cseq > 0
    runs_p = _parse_query_runs(pos_p, seq, cseq, cval, width=10)
    assert runs_p == [
        (0, 3, 0, 5, 0, 2),
        (3, 5, 5, 8, 10, 11),
        (5, 8, 0, 5, 20, 22),
    ]


def test_install_zigzag_indexer_on_model_wraps_custom_backend_and_caches_plan():
    class _DenseIndexer(nn.Module):
        def __init__(self, is_candidate_source: bool = False):
            super().__init__()
            self.uses_candidates = False
            self.is_candidate_source = is_candidate_source
            self.indexer_impl = "cann"
            self.calls = 0

        def _select(self, queries, keys, weights, query_positions, sequence_ids, state):
            self.calls += 1
            out = query_positions.unsqueeze(-1).expand(-1, -1, 4).clone()
            cand = (out[..., :2] % 2 == 0) if self.is_candidate_source else None
            return _DummyState(
                compression_ratio=state.compression_ratio,
                compressed_seq_ids=state.compressed_seq_ids,
                compressed_valid=state.compressed_valid,
                topk_indices=out,
                candidates=cand,
            )

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.l2 = _DenseIndexer(False)
            self.l8 = _DenseIndexer(False)
            self.l14 = _DenseIndexer(False)
            self.l20 = _DenseIndexer(True)
            # Simulate a custom backend kernel overwriting instance._select with a plain function on L2/L8/L14
            for layer in (self.l2, self.l8, self.l14):
                orig = layer._select
                layer._select = lambda q, k, w, p, s, st, _o=orig: _o(q, k, w, p, s, st)

    model = _ToyModel()
    stats, cache = install_zigzag_indexer(model)

    # Mock 2-rank CP where rank 0 gets [0..3, 12..15] on single doc of length 16 (ratio=2).
    ag_calls = 0
    a2a_calls = 0

    def fake_ag(out, inp, group=None):
        nonlocal ag_calls
        ag_calls += 1
        out.copy_(torch.tensor([10, 30, 50, 70], dtype=torch.int64))

    def fake_a2a(out, inp, output_split_sizes=None, input_split_sizes=None, group=None):
        nonlocal a2a_calls
        a2a_calls += 1
        # Identity echo for single-process mock verification
        out.copy_(inp)

    ps = SimpleNamespace(cp_enabled=True, cp_size=2, cp_rank=0, cp_group="mock")
    q = torch.randn(1, 8, 2, 4, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 4, dtype=torch.bfloat16)
    w = torch.randn(1, 8, 2, dtype=torch.float32)
    pos = torch.arange(8, dtype=torch.long).unsqueeze(0)
    seq = torch.ones(1, 8, dtype=torch.long)
    cseq = torch.ones(1, 8, dtype=torch.long)
    cseq._ds41_no_mask = True
    cval = torch.ones(1, 8, dtype=torch.bool)
    st_r2 = _DummyState(compression_ratio=2, compressed_seq_ids=cseq, compressed_valid=cval)
    cseq_r1 = torch.ones(1, 16, dtype=torch.long)
    cseq_r1._ds41_no_mask = True
    cval_r1 = torch.ones(1, 16, dtype=torch.bool)
    k_r1 = torch.randn(1, 16, 4, dtype=torch.bfloat16)
    st_r1 = _DummyState(compression_ratio=1, compressed_seq_ids=cseq_r1, compressed_valid=cval_r1)

    with (
        patch("veomni.distributed.parallel_state.get_parallel_state", return_value=ps),
        patch("torch.distributed.all_gather_into_tensor", side_effect=fake_ag),
        patch("torch.distributed.all_to_all_single", side_effect=fake_a2a),
    ):
        with torch.no_grad():
            model.l2._select(q, k, w, pos, seq, st_r2)
            model.l8._select(q, k, w, pos, seq, st_r2)
            model.l14._select(q, k, w, pos, seq, st_r2)
            model.l20._select(q, k_r1, w, pos, seq, st_r1)

    # L2 computes ratio=2 plan; L8 and L14 hit the cache; L20 computes ratio=1 plan.
    assert ag_calls == 2
    snap = stats.snapshot_and_reset()
    assert snap["rebalanced"] == 4
    assert snap["cache_hits"] == 2
    assert snap["work_reduction"] > 1.3
    cache.clear()


@pytest.mark.parametrize("world", [2, 4, 8, 16])
def test_canonical_and_packed_work_balance(world):
    works = [2 * i + 1 for i in range(2 * world)]
    assignments, owner = zigzag_plan(works)
    assert should_rebalance(works, assignments)
    totals = {works[a] + works[b] for a, b in assignments}
    assert len(totals) == 1  # Perfect 1.0x balance on canonical single-doc
    for r in range(world):
        order, send_s, recv_s, _ = build_exchange_splits(r, world, 4, assignments, owner)
        assert sum(send_s) == 8 and sum(recv_s) == 8
        assert sorted(order) == [0, 1]


@pytest.mark.parametrize("world", [2, 4, 8, 16])
@pytest.mark.parametrize("packed", [False, True])
def test_zigzag_end_to_end_bit_exact_simulation(world, packed):
    """Simulate full multi-rank all_to_all_single and prove bit-exact output parity."""
    torch.manual_seed(42 + world + int(packed))
    local_len = 12
    total_len = local_len * world
    half = local_len // 2
    heads, dim, topk, blocks, ratio = 4, 8, 6, 4, 2
    width = total_len // ratio

    full_q = torch.randn(1, total_len, heads, dim, dtype=torch.bfloat16)
    full_w = torch.randn(1, total_len, heads, dtype=torch.float32)
    full_k = torch.randn(1, width, dim, dtype=torch.bfloat16)

    if packed:
        doc_a = total_len // 2
        doc_b = total_len // 3
        doc_c = max(total_len - doc_a - doc_b - 2, 0)
        pad = total_len - doc_a - doc_b - doc_c
        seq_parts = [1] * doc_a + [2] * doc_b + [3] * doc_c + [0] * pad
        pos_parts = list(range(total_len))
        full_seq = torch.tensor([seq_parts], dtype=torch.long)
        full_pos = torch.tensor([pos_parts], dtype=torch.long)
        comp_seq = full_seq[:, ::ratio].contiguous()
        comp_valid = comp_seq > 0
    else:
        full_seq = None
        full_pos = torch.arange(total_len, dtype=torch.long).unsqueeze(0)
        comp_seq = None
        comp_valid = None

    def ref_select(queries, keys, weights, query_positions, sequence_ids):
        q_sig = queries[0].float().sum(dim=(-2, -1)).long()
        pos_sig = query_positions[0]
        seq_sig = torch.zeros_like(pos_sig) if sequence_ids is None else sequence_ids[0]
        base = (q_sig * 131 + pos_sig * 17 + seq_sig * 7).unsqueeze(-1)
        idx = (base + torch.arange(topk, dtype=torch.long)).unsqueeze(0)
        cand = ((base + torch.arange(blocks, dtype=torch.long)) % 2 == 0).unsqueeze(0)
        return idx, cand

    ref_indices, ref_cands = [], []
    works = []
    for r in range(world):
        sl = slice(r * local_len, (r + 1) * local_len)
        s_r = None if full_seq is None else full_seq[:, sl]
        idx, cand = ref_select(full_q[:, sl], full_k, full_w[:, sl], full_pos[:, sl], s_r)
        ref_indices.append(idx)
        ref_cands.append(cand)
        w0, w1 = compute_chunk_causal_work(full_pos[:, sl], s_r, comp_seq, comp_valid, width, ratio)
        works.extend((w0, w1))

    assignments, owner = zigzag_plan(works)
    splits_per_rank = [build_exchange_splits(r, world, half, assignments, owner) for r in range(world)]

    def sim_a2a(per_rank_tensors, forward=True):
        chunks_grid = [[None] * world for _ in range(world)]
        for r in range(world):
            in_splits = splits_per_rank[r][1] if forward else splits_per_rank[r][2]
            parts = per_rank_tensors[r].split(in_splits, dim=0)
            for dst in range(world):
                chunks_grid[r][dst] = parts[dst]
        return [torch.cat([chunks_grid[src][dst] for src in range(world)], dim=0) for dst in range(world)]

    q_sends = [
        pack_halves(full_q[0, r * local_len : (r + 1) * local_len], half, splits_per_rank[r][0]) for r in range(world)
    ]
    w_sends = [
        pack_halves(full_w[0, r * local_len : (r + 1) * local_len], half, splits_per_rank[r][0]) for r in range(world)
    ]
    p_sends = [
        pack_halves(full_pos[0, r * local_len : (r + 1) * local_len], half, splits_per_rank[r][0])
        for r in range(world)
    ]
    q_recvs = sim_a2a(q_sends, forward=True)
    w_recvs = sim_a2a(w_sends, forward=True)
    p_recvs = sim_a2a(p_sends, forward=True)
    if full_seq is not None:
        s_sends = [
            pack_halves(full_seq[0, r * local_len : (r + 1) * local_len], half, splits_per_rank[r][0])
            for r in range(world)
        ]
        s_recvs = sim_a2a(s_sends, forward=True)
    else:
        s_recvs = [None] * world

    bal_idx, bal_cand = [], []
    for r in range(world):
        s_r = None if s_recvs[r] is None else s_recvs[r].unsqueeze(0)
        idx, cand = ref_select(q_recvs[r].unsqueeze(0), full_k, w_recvs[r].unsqueeze(0), p_recvs[r].unsqueeze(0), s_r)
        bal_idx.append(idx[0])
        bal_cand.append(cand[0])

    idx_backs = sim_a2a(bal_idx, forward=False)
    cand_backs = sim_a2a(bal_cand, forward=False)
    for r in range(world):
        got_idx = pack_halves(idx_backs[r], half, splits_per_rank[r][0]).unsqueeze(0)
        got_cand = pack_halves(cand_backs[r], half, splits_per_rank[r][0]).unsqueeze(0)
        assert torch.equal(got_idx, ref_indices[r])
        assert torch.equal(got_cand, ref_cands[r])


@pytest.mark.parametrize("per_half_offset", [False, True])
def test_zigzag_select_by_ranges_both_modes(per_half_offset):
    """Verify zigzag_select_by_ranges dispatches correctly in whole-tensor and per-half-offset modes."""
    seq_len, half, heads, dim, topk = 8, 4, 2, 4, 3
    q = torch.randn(seq_len, 1, heads, dim, dtype=torch.bfloat16)
    w = torch.randn(seq_len, 1, heads, dtype=torch.float32)
    ks = torch.zeros(seq_len, dtype=torch.int32)
    ke = torch.arange(1, seq_len + 1, dtype=torch.int32)

    seen_offsets = []

    def fake_select(q_in, w_in, ks_in, ke_in, q_offset):
        seen_offsets.append(q_offset)
        s = q_in.shape[0]
        idx = ke_in.view(1, s, 1).expand(1, s, topk).contiguous()
        sc = w_in[:, 0, 0].view(1, s, 1).expand(1, s, topk).contiguous()
        return sc, idx

    def fake_ag(out, inp, group=None):
        out.copy_(torch.tensor([10, 30, 50, 70], dtype=torch.int64))

    def fake_a2a(out, inp, output_split_sizes=None, input_split_sizes=None, group=None):
        out.copy_(inp)

    stats = ZigzagStats()
    with (
        patch("torch.distributed.all_gather_into_tensor", side_effect=fake_ag),
        patch("torch.distributed.all_to_all_single", side_effect=fake_a2a),
    ):
        sc, idx = zigzag_select_by_ranges(
            q,
            w,
            ks,
            ke,
            fake_select,
            cp_group="mock",
            cp_rank=0,
            cp_size=2,
            per_half_offset=per_half_offset,
            stats=stats,
        )

    assert sc.shape == (1, seq_len, topk)
    assert idx.shape == (1, seq_len, topk)
    assert stats.rebalanced == 1
    if per_half_offset:
        # Rank 0 receives chunks (0, 3) -> global offsets [0, 3 * half]
        assert seen_offsets == [0, 3 * half]
    else:
        assert seen_offsets == [None]


@pytest.mark.parametrize("per_half_offset", [False, True])
def test_zigzag_select_by_ranges_three_tuple_emitted(per_half_offset: bool):
    """DeepSeek-V4.1 candidate-source layers return (None, indices, bool_emitted)."""
    seq_len, heads, dim, topk, num_blocks = 8, 2, 4, 3, 5
    q = torch.randn(seq_len, 1, heads, dim)
    w = torch.randn(seq_len, 1, heads)
    ks = torch.zeros(seq_len, dtype=torch.int32)
    ke = torch.arange(1, seq_len + 1, dtype=torch.int32)

    def fake_select(q_in, w_in, ks_in, ke_in, q_offset):
        s = q_in.shape[0]
        idx = ke_in.view(1, s, 1).expand(1, s, topk).contiguous()
        emitted = (ke_in.view(1, s, 1) % 2 == 0).expand(1, s, num_blocks).contiguous()
        return None, idx, emitted

    def fake_ag(out, inp, group=None):
        out.copy_(torch.tensor([10, 30, 50, 70], dtype=torch.int64))

    def fake_a2a(out, inp, output_split_sizes=None, input_split_sizes=None, group=None):
        out.copy_(inp)

    stats = ZigzagStats()
    with (
        patch("torch.distributed.all_gather_into_tensor", side_effect=fake_ag),
        patch("torch.distributed.all_to_all_single", side_effect=fake_a2a),
    ):
        sc, idx, emitted = zigzag_select_by_ranges(
            q,
            w,
            ks,
            ke,
            fake_select,
            cp_group="mock",
            cp_rank=0,
            cp_size=2,
            per_half_offset=per_half_offset,
            stats=stats,
        )

    assert sc is None
    assert idx.shape == (1, seq_len, topk)
    assert emitted.shape == (1, seq_len, num_blocks)
    assert emitted.dtype == torch.bool
    assert stats.rebalanced == 1


def test_zigzag_select_by_ranges_min_work_skips_short_sequences():
    """Short sequences below min_work skip rebalancing with zero AllToAll calls."""
    seq_len, heads, dim, topk = 8, 2, 4, 3
    q = torch.randn(seq_len, 1, heads, dim)
    w = torch.randn(seq_len, 1, heads)
    ks = torch.zeros(seq_len, dtype=torch.int32)
    ke = torch.arange(1, seq_len + 1, dtype=torch.int32)

    def fake_select(q_in, w_in, ks_in, ke_in, q_offset):
        s = q_in.shape[0]
        return None, ke_in.view(1, s, 1).expand(1, s, topk).contiguous()

    def fake_ag(out, inp, group=None):
        # High relative imbalance (120 vs 40 => 1.5x), but total work < min_work
        out.copy_(torch.tensor([10, 30, 50, 70], dtype=torch.int64))

    def fail_a2a(*args, **kwargs):
        raise AssertionError("all_to_all_single should not be called when orig_max_work < min_work")

    stats = ZigzagStats()
    with (
        patch("torch.distributed.all_gather_into_tensor", side_effect=fake_ag),
        patch("torch.distributed.all_to_all_single", side_effect=fail_a2a),
    ):
        sc, idx = zigzag_select_by_ranges(
            q,
            w,
            ks,
            ke,
            fake_select,
            cp_group="mock",
            cp_rank=0,
            cp_size=2,
            min_work=1_000,
            stats=stats,
        )

    assert sc is None
    assert idx.shape == (1, seq_len, topk)
    assert stats.skipped == 1
    assert stats.rebalanced == 0
