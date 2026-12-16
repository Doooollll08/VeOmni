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

"""Context parallelism for DeepSeek-V4 sparse attention."""

from .dsa_cp import all_gather_compressed_rows, all_gather_kv, exchange_compressor_halos
from .sharding import (
    CompressorShardPlan,
    empty_compressed_rows,
    local_window_range,
    local_window_token_indices,
    plan_compressor_shard,
    rebase_window_indices,
    window_owner_counts,
)
from .support import check_cp_platform_support
from .zigzag import (
    DEFAULT_ZIGZAG_MIN_WORK,
    ZigzagStats,
    build_exchange_splits,
    compute_chunk_causal_work,
    get_zigzag_min_work,
    install_zigzag_indexer,
    pack_halves,
    parse_contiguous_query_runs,
    should_rebalance,
    zigzag_plan,
    zigzag_select_by_ranges,
)


__all__ = [
    "CompressorShardPlan",
    "DEFAULT_ZIGZAG_MIN_WORK",
    "ZigzagStats",
    "all_gather_compressed_rows",
    "check_cp_platform_support",
    "all_gather_kv",
    "build_exchange_splits",
    "compute_chunk_causal_work",
    "empty_compressed_rows",
    "exchange_compressor_halos",
    "get_zigzag_min_work",
    "install_zigzag_indexer",
    "local_window_range",
    "local_window_token_indices",
    "pack_halves",
    "parse_contiguous_query_runs",
    "plan_compressor_shard",
    "rebase_window_indices",
    "should_rebalance",
    "window_owner_counts",
    "zigzag_plan",
    "zigzag_select_by_ranges",
]
