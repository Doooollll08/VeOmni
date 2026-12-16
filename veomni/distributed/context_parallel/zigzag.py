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

"""Work-balanced Zigzag Context Parallelism for DeepSeek-V4.1 dense Indexers.

In DeepSeek-V4.1, DSA attention is fixed-width (``sliding_window + topk``) and
candidate-restricted Indexers (``uses_candidates=True``) are fixed-width
(``candidate_topk_blocks * candidate_block_size``), while MoE/mHC/FFN are
token-wise. The only causal-triangular ``O(T^2)`` CP imbalance across ranks
occurs inside dense Indexer layers (``not module.uses_candidates``, e.g. L2,
L8, L14, and candidate-source L20).

This module splits each CP rank's local queries into two equal halves (``2*W``
chunks globally), computes each chunk's exact causal key visibility (for both
single-document and multi-document packed sequences), and assigns every rank a
symmetric Zigzag pair ``(order[r], order[2*W - 1 - r])``:

- Single document: ``order`` is monotonic, yielding the canonical textbook
  Zigzag pairing ``(r, 2*W - 1 - r)`` with exact 1.0x balance (~1.94x peak
  work reduction at ``cp_size=16``).
- Multi-document packed microbatches: sorting the ``2*W`` chunks by exact
  causal work before symmetric pairing balances arbitrary document layouts too.

Because the Indexer runs under ``torch.no_grad()``, all-to-all redistribution
before and after local scoring preserves exact bit-for-bit parity for any
``cp_size >= 2``, any even local sequence length, any device (CUDA / Ascend
NPU), and any Indexer kernel backend (``eager``, ``triton``, ``deepselect``,
``cann``, etc.).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from functools import wraps
from typing import Callable

import torch
import torch.distributed as dist


@dataclass
class ZigzagStats:
    """Lightweight per-step telemetry for Zigzag CP rebalancing."""

    rebalanced: int = 0
    skipped: int = 0
    cache_hits: int = 0
    orig_max_work: int = 0
    new_max_work: int = 0

    def snapshot_and_reset(self) -> dict[str, float | int]:
        ratio = (self.orig_max_work / self.new_max_work) if self.new_max_work > 0 else 1.0
        out = {
            "rebalanced": self.rebalanced,
            "skipped": self.skipped,
            "cache_hits": self.cache_hits,
            "work_reduction": round(ratio, 4),
        }
        self.rebalanced = 0
        self.skipped = 0
        self.cache_hits = 0
        self.orig_max_work = 0
        self.new_max_work = 0
        return out


def compute_chunk_causal_work(
    query_positions: torch.Tensor,
    sequence_ids: torch.Tensor | None,
    compressed_seq_ids: torch.Tensor | None,
    compressed_valid: torch.Tensor | None,
    width: int,
    ratio: int,
) -> tuple[int, int]:
    """Return exact total visible key counts for the first and second halves."""
    pos0 = query_positions[0]
    half = pos0.numel() // 2
    if sequence_ids is None:
        vis = ((pos0 + 1) // ratio).clamp_(min=0, max=width)
    else:
        seq0 = sequence_ids[0]
        docs0 = compressed_seq_ids[0]
        valid0 = compressed_valid[0]
        vis = torch.zeros_like(pos0)
        for d in seq0.unique().tolist():
            if d <= 0:
                continue
            q_mask = seq0 == d
            k_ids = torch.where((docs0 == d) & valid0)[0]
            if k_ids.numel() == 0:
                continue
            k_base = int(k_ids[0].item())
            doc_w = int(k_ids.numel())
            vis[q_mask] = (((pos0[q_mask] + 1) // ratio) - k_base).clamp_(min=0, max=doc_w)
    return int(vis[:half].sum().item()), int(vis[half:].sum().item())


def zigzag_plan(chunk_works: list[int]) -> tuple[list[tuple[int, int]], list[int]]:
    """Build symmetric Zigzag chunk assignments for ``W = len(chunk_works) // 2`` ranks.

    Returns:
        assignments: ``assignments[dst_rank] = (chunk_low, chunk_high)`` where
            each chunk id is ``2 * src_rank + half_idx``.
        owner: ``owner[chunk_id] = dst_rank``.
    """
    n_chunks = len(chunk_works)
    if n_chunks < 4 or n_chunks % 2 != 0:
        raise ValueError(f"zigzag_plan requires 2*W chunks with W>=2, got {n_chunks}")
    world = n_chunks // 2
    # Stable sort by (causal_work, chunk_id): on a single monotonic document this
    # produces [0, 1, ..., 2W-1] -> rank r gets the textbook pair (r, 2W-1-r).
    order = sorted(range(n_chunks), key=lambda cid: (chunk_works[cid], cid))
    assignments: list[tuple[int, int]] = []
    owner = [0] * n_chunks
    for dst in range(world):
        low = order[dst]
        high = order[n_chunks - 1 - dst]
        assignments.append((low, high))
        owner[low] = dst
        owner[high] = dst
    return assignments, owner


def should_rebalance(chunk_works: list[int], assignments: list[tuple[int, int]], min_gain: float = 1.05) -> bool:
    """Return True when Zigzag strictly reduces the bottleneck rank's causal work."""
    world = len(assignments)
    orig_max = max(chunk_works[2 * r] + chunk_works[2 * r + 1] for r in range(world))
    if orig_max <= 0:
        return False
    new_max = max(chunk_works[a] + chunk_works[b] for a, b in assignments)
    return orig_max >= new_max * min_gain


def build_exchange_splits(
    rank: int,
    world: int,
    half: int,
    assignments: list[tuple[int, int]],
    owner: list[int],
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Compute ``all_to_all_single`` send/recv split sizes and local half order.

    Returns:
        send_order: permutation of local halves ``[0, 1]`` ordered by destination rank.
        send_splits: length-``W`` list of row counts sent to each destination rank.
        recv_splits: length-``W`` list of row counts received from each source rank.
        recv_src_chunks: chunk ids in the exact order they land in the recv buffer.
    """
    local_chunks = [2 * rank, 2 * rank + 1]
    send_order = sorted((0, 1), key=lambda h: (owner[local_chunks[h]], h))
    send_splits = [0] * world
    for h in send_order:
        send_splits[owner[local_chunks[h]]] += half

    recv_splits = [0] * world
    recv_by_src: list[list[int]] = [[] for _ in range(world)]
    for cid in sorted(assignments[rank]):
        src = cid // 2
        recv_splits[src] += half
        recv_by_src[src].append(cid)
    recv_src_chunks = [cid for src_list in recv_by_src for cid in src_list]
    return send_order, send_splits, recv_splits, recv_src_chunks


def parse_contiguous_query_runs(
    query_positions: torch.Tensor,
    sequence_ids: torch.Tensor | None,
    compressed_seq_ids: torch.Tensor | None,
    compressed_valid: torch.Tensor | None,
    width: int,
) -> list[tuple[int, int, int, int, int, int]] | None:
    """Split queries into maximal contiguous ``(seq_id, pos+1)`` runs.

    Handles both normal contiguous CP slices and Zigzag-rebalanced slices where
    two non-contiguous halves of the same document reside on the same rank.
    Returns ``None`` if compressed keys for any active document are non-contiguous.
    """
    pos0 = query_positions[0]
    seq_len = int(pos0.numel())
    if seq_len == 0:
        return []

    if sequence_ids is None:
        if seq_len == 1:
            g = int(pos0[0].item())
            return [(0, 1, 0, width, g, g)]
        breaks = torch.nonzero(pos0[1:] != pos0[:-1] + 1, as_tuple=False).flatten().tolist()
        starts = [0] + [int(b) + 1 for b in breaks]
        ends = starts[1:] + [seq_len]
        return [
            (q0, q1, 0, width, int(pos0[q0].item()), int(pos0[q1 - 1].item()))
            for q0, q1 in zip(starts, ends, strict=True)
        ]

    seq0 = sequence_ids[0]
    cseq0 = compressed_seq_ids[0]
    cval0 = compressed_valid[0]
    doc_k_bounds: dict[int, tuple[int, int]] = {}
    for d in seq0.unique().tolist():
        if d <= 0:
            continue
        k_ids = torch.where((cseq0 == d) & cval0)[0]
        if k_ids.numel() == 0:
            continue
        k0, k1 = int(k_ids[0].item()), int(k_ids[-1].item()) + 1
        if k1 - k0 != k_ids.numel():
            return None
        doc_k_bounds[int(d)] = (k0, k1)

    if seq_len == 1:
        starts, ends = [0], [1]
    else:
        break_mask = (seq0[1:] != seq0[:-1]) | (pos0[1:] != pos0[:-1] + 1)
        breaks = torch.nonzero(break_mask, as_tuple=False).flatten().tolist()
        starts = [0] + [int(b) + 1 for b in breaks]
        ends = starts[1:] + [seq_len]

    parsed: list[tuple[int, int, int, int, int, int]] = []
    for q0, q1 in zip(starts, ends, strict=True):
        d = int(seq0[q0].item())
        if d <= 0 or d not in doc_k_bounds:
            continue
        k0, k1 = doc_k_bounds[d]
        parsed.append((q0, q1, k0, k1, int(pos0[q0].item()), int(pos0[q1 - 1].item())))
    return parsed


def pack_halves(tensor: torch.Tensor, half: int, order: list[int]) -> torch.Tensor:
    """Reorder two equal halves along dim 0 according to ``order`` (a perm of ``[0, 1]``)."""
    if order == [0, 1]:
        return tensor.contiguous()
    return torch.cat((tensor[half:], tensor[:half]), dim=0).contiguous()


def _a2a(tensor: torch.Tensor, recv_splits: list[int], send_splits: list[int], group) -> torch.Tensor:
    if tensor.dtype == torch.bool:
        return _a2a(tensor.to(torch.uint8), recv_splits, send_splits, group).bool()
    out = torch.empty_like(tensor)
    dist.all_to_all_single(
        out,
        tensor.contiguous(),
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=group,
    )
    return out


class _ZigzagPlanCache:
    """Cross-layer per-microbatch plan & metadata cache (e.g. reused across L2, L8, L14)."""

    def __init__(self):
        self._entries: dict[tuple, dict] = {}
        self._seq_id: int | None = None
        self._seq_ref = None

    def clear(self):
        self._entries.clear()
        self._seq_id = None
        self._seq_ref = None

    def get(self, key: tuple):
        return self._entries.get(key)

    def put(self, key: tuple, seq_tensor: torch.Tensor | None, value: dict):
        seq_id = id(seq_tensor) if seq_tensor is not None else None
        if seq_id != self._seq_id:
            # New micro-batch: drop stale entries from the previous micro-batch.
            self._entries.clear()
            self._seq_id = seq_id
            self._seq_ref = seq_tensor
        self._entries[key] = value


def _wrap_select(
    original: Callable,
    *,
    is_bound: bool,
    min_gain: float,
    stats: ZigzagStats,
    cache: _ZigzagPlanCache,
) -> Callable:
    """Build a Zigzag-rebalanced wrapper around a ``DeepseekV41Indexer._select`` callable."""

    def _call_orig(inst, queries, keys, weights, query_positions, sequence_ids, state):
        if is_bound:
            return original(queries, keys, weights, query_positions, sequence_ids, state)
        return original(inst, queries, keys, weights, query_positions, sequence_ids, state)

    def _run(inst, queries, keys, weights, query_positions, sequence_ids, state):
        from ..parallel_state import get_parallel_state

        ps = get_parallel_state()
        if (
            inst.uses_candidates
            or not ps.cp_enabled
            or ps.cp_size < 2
            or queries.shape[0] != 1
            or queries.shape[1] < 2
            or queries.shape[1] % 2 != 0
            or torch.is_grad_enabled()
        ):
            return _call_orig(inst, queries, keys, weights, query_positions, sequence_ids, state)

        group = ps.cp_group
        world = ps.cp_size
        rank = ps.cp_rank
        length = queries.shape[1]
        half = length // 2
        width = keys.shape[1]
        ratio = state.compression_ratio

        if sequence_ids is not None and (state.compressed_seq_ids is None or state.compressed_valid is None):
            return _call_orig(inst, queries, keys, weights, query_positions, sequence_ids, state)

        # Safe cross-layer cache key: when compressed_seq_ids carries `_ds41_no_mask`, all layers
        # sharing `(sequence_ids, ratio, width)` in the same micro-batch have identical
        # `query_positions` (arange + cp_rank * length) and compressed doc boundaries, so we
        # reuse the Zigzag plan AND exchanged `(p_recv, s_recv)` across L2 -> L8 -> L14.
        cache_key = None
        if (
            sequence_ids is not None
            and not sequence_ids.is_inference()
            and getattr(state.compressed_seq_ids, "_ds41_no_mask", False)
        ):
            cache_key = (id(sequence_ids), sequence_ids._version, length, width, ratio, world, rank)

        entry = cache.get(cache_key) if cache_key is not None else None
        if entry is not None:
            stats.cache_hits += 1
            if not entry["enabled"]:
                stats.skipped += 1
                return _call_orig(inst, queries, keys, weights, query_positions, sequence_ids, state)
            send_order = entry["send_order"]
            send_splits = entry["send_splits"]
            recv_splits = entry["recv_splits"]
            p_recv = entry["p_recv"]
            s_recv = entry["s_recv"]
            stats.rebalanced += 1
            stats.orig_max_work += entry["orig_max"]
            stats.new_max_work += entry["new_max"]
        else:
            w0, w1 = compute_chunk_causal_work(
                query_positions,
                sequence_ids,
                state.compressed_seq_ids,
                state.compressed_valid,
                width,
                ratio,
            )
            local_work = torch.tensor([w0, w1], dtype=torch.int64, device=queries.device)
            all_work = torch.empty(2 * world, dtype=torch.int64, device=queries.device)
            dist.all_gather_into_tensor(all_work, local_work, group=group)
            chunk_works = all_work.tolist()

            assignments, owner = zigzag_plan(chunk_works)
            enabled = should_rebalance(chunk_works, assignments, min_gain=min_gain)
            orig_max = max(chunk_works[2 * r] + chunk_works[2 * r + 1] for r in range(world))
            new_max = max(chunk_works[a] + chunk_works[b] for a, b in assignments)
            if not enabled:
                stats.skipped += 1
                if cache_key is not None:
                    cache.put(cache_key, sequence_ids, {"enabled": False})
                return _call_orig(inst, queries, keys, weights, query_positions, sequence_ids, state)

            send_order, send_splits, recv_splits, _ = build_exchange_splits(rank, world, half, assignments, owner)
            p_send = pack_halves(query_positions[0], half, send_order)
            if sequence_ids is not None:
                s_send = pack_halves(sequence_ids[0], half, send_order)
                # Coalesce both int64 metadata tensors into a single all_to_all_single.
                meta_send = torch.stack((p_send, s_send), dim=-1)
                meta_recv = _a2a(meta_send, recv_splits, send_splits, group)
                p_recv = meta_recv[:, 0].contiguous().unsqueeze(0)
                s_recv = meta_recv[:, 1].contiguous().unsqueeze(0)
            else:
                p_recv = _a2a(p_send, recv_splits, send_splits, group).unsqueeze(0)
                s_recv = None

            stats.rebalanced += 1
            stats.orig_max_work += orig_max
            stats.new_max_work += new_max
            if cache_key is not None:
                cache.put(
                    cache_key,
                    sequence_ids,
                    {
                        "enabled": True,
                        "send_order": send_order,
                        "send_splits": send_splits,
                        "recv_splits": recv_splits,
                        "p_recv": p_recv,
                        "s_recv": s_recv,
                        "orig_max": orig_max,
                        "new_max": new_max,
                    },
                )

        q_send = pack_halves(queries[0], half, send_order)
        w_send = pack_halves(weights[0], half, send_order)
        q_recv = _a2a(q_send, recv_splits, send_splits, group).unsqueeze(0)
        w_recv = _a2a(w_send, recv_splits, send_splits, group).unsqueeze(0)

        balanced_state = _call_orig(inst, q_recv, keys, w_recv, p_recv, s_recv, state)

        # Reverse all-to-all returns each rank's computed halves in original order.
        idx_back = _a2a(balanced_state.topk_indices[0], send_splits, recv_splits, group)
        indices = pack_halves(idx_back, half, send_order).unsqueeze(0)

        candidates = balanced_state.candidates
        if candidates is not None:
            cand_back = _a2a(candidates[0], send_splits, recv_splits, group)
            candidates = pack_halves(cand_back, half, send_order).unsqueeze(0)

        return replace(balanced_state, topk_indices=indices, candidates=candidates)

    if is_bound:

        @wraps(original)
        def bound_wrapper(queries, keys, weights, query_positions, sequence_ids, state):
            return _run(original.__self__, queries, keys, weights, query_positions, sequence_ids, state)

        bound_wrapper._veomni_zigzag_wrapped = True
        return bound_wrapper

    @wraps(original)
    def unbound_wrapper(self, queries, keys, weights, query_positions, sequence_ids, state):
        return _run(self, queries, keys, weights, query_positions, sequence_ids, state)

    unbound_wrapper._veomni_zigzag_wrapped = True
    return unbound_wrapper


def install_zigzag_indexer(
    target,
    *,
    min_gain: float = 1.05,
    stats: ZigzagStats | None = None,
    cache: _ZigzagPlanCache | None = None,
) -> tuple[ZigzagStats, _ZigzagPlanCache]:
    """Install Zigzag CP balancing on a ``DeepseekV41Indexer`` class, instance, or model.

    Supports:
    - An ``nn.Module`` model (wraps every dense ``not indexer.uses_candidates`` instance,
      including instances already wrapped by custom backend kernels);
    - A single ``DeepseekV41Indexer`` instance;
    - A ``DeepseekV41Indexer`` class (backwards-compatible with class-level patching).
    """
    stats = stats if stats is not None else ZigzagStats()
    cache = cache if cache is not None else _ZigzagPlanCache()

    if isinstance(target, type):
        if not getattr(target._select, "_veomni_zigzag_wrapped", False):
            target._select = _wrap_select(
                target._select, is_bound=False, min_gain=min_gain, stats=stats, cache=cache
            )
        return stats, cache

    # Model-level install: find every dense indexer instance.
    if hasattr(target, "modules") and not hasattr(target, "_select"):
        for mod in target.modules():
            if hasattr(mod, "_select") and hasattr(mod, "uses_candidates") and not mod.uses_candidates:
                if getattr(mod._select, "_veomni_zigzag_wrapped", False):
                    continue
                orig = mod._select
                is_bound = hasattr(orig, "__self__")
                if is_bound:
                    mod._select = _wrap_select(orig, is_bound=True, min_gain=min_gain, stats=stats, cache=cache)
                else:
                    # Instance already has a plain function assigned (e.g., a backend kernel wrapper).
                    wrapped = _wrap_select(
                        lambda _self, *a, _o=orig: _o(*a),
                        is_bound=False,
                        min_gain=min_gain,
                        stats=stats,
                        cache=cache,
                    )

                    @wraps(orig)
                    def _bound_plain(queries, keys, weights, query_positions, sequence_ids, state, _m=mod, _w=wrapped):
                        return _w(_m, queries, keys, weights, query_positions, sequence_ids, state)

                    _bound_plain._veomni_zigzag_wrapped = True
                    mod._select = _bound_plain
        return stats, cache

    # Single indexer instance.
    if not getattr(target._select, "_veomni_zigzag_wrapped", False):
        orig = target._select
        if hasattr(orig, "__self__"):
            target._select = _wrap_select(orig, is_bound=True, min_gain=min_gain, stats=stats, cache=cache)
        else:
            wrapped = _wrap_select(
                lambda _self, *a, _o=orig: _o(*a),
                is_bound=False,
                min_gain=min_gain,
                stats=stats,
                cache=cache,
            )

            @wraps(orig)
            def _bound_single(queries, keys, weights, query_positions, sequence_ids, state, _m=target, _w=wrapped):
                return _w(_m, queries, keys, weights, query_positions, sequence_ids, state)

            _bound_single._veomni_zigzag_wrapped = True
            target._select = _bound_single
    return stats, cache


# Backward-compatible aliases matching the legacy npu/zigzag.py names.
_chunk_causal_work = compute_chunk_causal_work
_exchange_splits = build_exchange_splits
_pack_halves = pack_halves
install_zigzag = install_zigzag_indexer


DEFAULT_ZIGZAG_MIN_WORK = 100_000_000


def get_zigzag_min_work() -> int:
    """Return the minimum heaviest-rank causal work (query x key pairs) to trigger Zigzag CP."""
    raw = os.getenv("VEOMNI_CP_ZIGZAG_MIN_WORK")
    if raw is None or raw == "":
        return DEFAULT_ZIGZAG_MIN_WORK
    return max(0, int(raw))


def zigzag_select_by_ranges(
    query: torch.Tensor,
    weights: torch.Tensor,
    range_starts: torch.Tensor,
    range_ends: torch.Tensor,
    select_fn: Callable[..., tuple],
    *,
    cp_group,
    cp_rank: int,
    cp_size: int,
    per_half_offset: bool = False,
    min_gain: float = 1.05,
    min_work: int = 0,
    max_possible_work: int | None = None,
    stats: ZigzagStats | None = None,
) -> tuple:
    """Work-balanced Zigzag CP wrapper for range-based dense Indexers (DeepSeek-V4 / V4.1).

    Expects ``query`` in ``[S, B, H, D]``, ``weights`` in ``[S, B, H]``, and
    ``range_starts`` / ``range_ends`` in ``[S]`` (int32/int64) with ``B == 1``
    and even ``S >= 2``. Uses exact per-query causal key counts
    ``(range_ends - range_starts).clamp(min=0)`` to balance both single-document
    and packed multi-document sequences without altering output indices.

    Rebalancing is skipped (with zero AllToAll overhead) whenever the heaviest
    rank's causal work is below ``min_work`` or the predicted speedup is below
    ``min_gain``. When ``max_possible_work`` (e.g. ``S * compressed_len``,
    identical across ranks) is provided and already below ``min_work``, the
    skip happens on CPU with zero device syncs and zero collectives.

    ``select_fn`` may return either ``(scores, indices)`` or
    ``(scores, indices, emitted)`` (e.g. candidate blocks published by a
    candidate-source layer in DeepSeek-V4.1); any per-query tensor with shape
    ``[1, S, ...]`` is automatically redistributed back to its owning rank.

    When ``per_half_offset=True`` (for backends such as CANN that require a single
    contiguous ``query_offset`` per call), ``select_fn`` is invoked once per
    received half with ``query_offset = src_chunk_id * half``.
    """
    seq_len, batch = query.shape[:2]
    if cp_size < 2 or batch != 1 or seq_len < 2 or seq_len % 2 != 0:
        return select_fn(query, weights, range_starts, range_ends, None)
    if min_work > 0 and max_possible_work is not None and max_possible_work < min_work:
        if stats is not None:
            stats.skipped += 1
        return select_fn(query, weights, range_starts, range_ends, None)

    half = seq_len // 2
    vis = (range_ends - range_starts).clamp(min=0)
    local_work = torch.stack((vis[:half].sum(), vis[half:].sum())).to(dtype=torch.int64)
    all_work = torch.empty(2 * cp_size, dtype=torch.int64, device=query.device)
    dist.all_gather_into_tensor(all_work, local_work, group=cp_group)
    chunk_works = all_work.tolist()

    orig_max_work = max(chunk_works[2 * r] + chunk_works[2 * r + 1] for r in range(cp_size))
    assignments, owner = zigzag_plan(chunk_works)
    if orig_max_work < min_work or not should_rebalance(chunk_works, assignments, min_gain=min_gain):
        if stats is not None:
            stats.skipped += 1
        return select_fn(query, weights, range_starts, range_ends, None)

    if stats is not None:
        stats.rebalanced += 1
        stats.orig_max_work += orig_max_work
        stats.new_max_work += max(chunk_works[a] + chunk_works[b] for a, b in assignments)

    send_order, send_splits, recv_splits, recv_src_chunks = build_exchange_splits(
        cp_rank, cp_size, half, assignments, owner
    )

    q_send = pack_halves(query, half, send_order)
    w_send = pack_halves(weights, half, send_order)
    rs_send = pack_halves(range_starts, half, send_order)
    re_send = pack_halves(range_ends, half, send_order)
    ranges_send = torch.stack((rs_send, re_send), dim=-1)

    q_recv = _a2a(q_send, recv_splits, send_splits, cp_group)
    w_recv = _a2a(w_send, recv_splits, send_splits, cp_group)
    ranges_recv = _a2a(ranges_send, recv_splits, send_splits, cp_group)
    ks_recv = ranges_recv[:, 0].contiguous()
    ke_recv = ranges_recv[:, 1].contiguous()

    def _restore(tensor: torch.Tensor | None) -> torch.Tensor | None:
        if tensor is not None and tensor.ndim >= 2 and tensor.shape[0] == 1 and tensor.shape[1] == seq_len:
            back = _a2a(tensor[0], send_splits, recv_splits, cp_group)
            return pack_halves(back, half, send_order).unsqueeze(0)
        return tensor

    if per_half_offset:
        out0 = select_fn(q_recv[:half], w_recv[:half], ks_recv[:half], ke_recv[:half], recv_src_chunks[0] * half)
        out1 = select_fn(q_recv[half:], w_recv[half:], ks_recv[half:], ke_recv[half:], recv_src_chunks[1] * half)
        merged = tuple(
            None if a is None else torch.cat((a, b), dim=1) for a, b in zip(out0, out1, strict=True)
        )
    else:
        merged = select_fn(q_recv, w_recv, ks_recv, ke_recv, None)

    return tuple(_restore(t) for t in merged)
