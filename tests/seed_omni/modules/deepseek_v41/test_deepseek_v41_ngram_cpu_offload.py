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

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from scripts.ci.accelerator.launch_plan import LaunchSpec

from veomni.distributed.torch_parallelize import (
    _collect_cpu_offload_module_params,
    _materialize_and_load_weights,
)
from veomni.models.checkpoint.weights import init_empty_weights
from veomni.models.seed_omni.modules.deepseek_v41.checkpoint_tensor_converter import (
    QUANT_BLOCK_SIZE,
    SCALE_FMT,
    quant_fp8_blockwise,
)
from veomni.models.seed_omni.modules.deepseek_v41.ngram.configuration import DeepseekV41NgramConfig
from veomni.models.seed_omni.modules.deepseek_v41.ngram.modeling import (
    DeepseekV41Ngram,
    DeepseekV41NgramTable,
    dequantize_rows,
)
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type


pytestmark = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))
_HAS_ACCELERATOR = IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE


def _tiny_ngram_config(*, cpu_offload: bool, quantized: bool) -> DeepseekV41NgramConfig:
    return DeepseekV41NgramConfig(
        vocab_size=256,
        hash_vocab_size=64,
        compressed_vocab_size=64,
        num_embeddings=[1024, 1024],
        layer_ids=[1, 14],
        max_ngram_size=3,
        n_heads=4,
        head_dim=QUANT_BLOCK_SIZE,
        make_table_rows_divisible_by=8,
        freeze=quantized,
        cpu_offload=cpu_offload,
        weight_quantization=(
            {"weight_block_size": [QUANT_BLOCK_SIZE, QUANT_BLOCK_SIZE], "scale_fmt": SCALE_FMT} if quantized else None
        ),
    )


class _DummyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 16)

    def init_weights(self) -> None:
        nn.init.ones_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)


class _DummyComposedModel(nn.Module):
    def __init__(self, ngram: DeepseekV41Ngram) -> None:
        super().__init__()
        self.ngram = ngram
        self.backbone = _DummyBackbone()

    def init_weights(self) -> None:
        self.ngram.init_weights()
        self.backbone.init_weights()


def test_ngram_cpu_offload_parallel_plan_and_ignored_params():
    """Verify cpu_offload=True skips emb sharding and marks only ngram params for FSDP ignore."""
    offload_mod = DeepseekV41Ngram(_tiny_ngram_config(cpu_offload=True, quantized=True))
    sharded_mod = DeepseekV41Ngram(_tiny_ngram_config(cpu_offload=False, quantized=True))

    assert not offload_mod.get_parallel_plan().extra_parallel_plan
    assert "emb" in sharded_mod.get_parallel_plan().extra_parallel_plan

    composed = _DummyComposedModel(offload_mod)
    ignored = _collect_cpu_offload_module_params(composed)
    assert ignored == set(offload_mod.parameters())
    assert not any(p in ignored for p in composed.backbone.parameters())


def test_cpu_offload_lookup_quantized_and_unquantized_parity():
    """Verify _cpu_offload_lookup matches F.embedding bit-for-bit for FP8, empty, and BF16 backward."""
    torch.manual_seed(0)
    num_rows, dim = 256, QUANT_BLOCK_SIZE

    q_table = DeepseekV41NgramTable(num_rows, dim, quant_dtype=torch.float8_e4m3fn, device="cpu")
    packed, scale = quant_fp8_blockwise(torch.randn(num_rows, dim, dtype=torch.bfloat16), block=(1, QUANT_BLOCK_SIZE))
    q_table.weight.data.copy_(packed)
    q_table.weight_scale.data.copy_(scale)

    ids = torch.randint(0, num_rows, (2, 64, 8), dtype=torch.long)
    out = q_table._cpu_offload_lookup(ids, torch.device("cpu"))
    ref = dequantize_rows(F.embedding(ids, q_table.weight), F.embedding(ids, q_table.weight_scale))
    assert torch.equal(out, ref)

    empty_ids = torch.empty((1, 0, 8), dtype=torch.long)
    empty_out = q_table._cpu_offload_lookup(empty_ids, torch.device("cpu"))
    assert empty_out.shape == (1, 0, 8, dim) and empty_out.dtype == torch.bfloat16

    u_table = DeepseekV41NgramTable(num_rows, dim, quant_dtype=None, device="cpu").to(torch.bfloat16)
    u_table.weight.requires_grad_(True)
    u_ref = DeepseekV41NgramTable(num_rows, dim, quant_dtype=None, device="cpu").to(torch.bfloat16)
    u_ref.weight.data.copy_(u_table.weight.data)
    u_ref.weight.requires_grad_(True)

    grad_out = torch.randn(2, 64, 8, dim, dtype=torch.bfloat16)
    out_u = u_table._cpu_offload_lookup(ids, torch.device("cpu"))
    out_u.backward(grad_out)
    ref_u = F.embedding(ids, u_ref.weight)
    ref_u.backward(grad_out)

    assert torch.equal(out_u.detach(), ref_u.detach())
    torch.testing.assert_close(u_table.weight.grad, u_ref.weight.grad, atol=1e-2, rtol=1e-2)


@pytest.mark.launch_plan(provider=LaunchSpec(device="accelerator"))
@pytest.mark.skipif(not _HAS_ACCELERATOR, reason="requires GPU or NPU accelerator")
@pytest.mark.parametrize("quantized", [True, False])
@pytest.mark.parametrize("use_mapping_weights", [False, True])
def test_ngram_cpu_offload_materialize_and_forward_real_accelerator(quantized: bool, use_mapping_weights: bool):
    """End-to-end meta-init materialization and forward/backward parity on a real accelerator."""
    accel_type = get_device_type()
    accel = torch.device(accel_type)
    cfg = _tiny_ngram_config(cpu_offload=True, quantized=quantized)

    with init_empty_weights():
        composed = _DummyComposedModel(DeepseekV41Ngram(cfg))

    weights_path = {"ngram": None, "backbone": None} if use_mapping_weights else None
    _materialize_and_load_weights(
        composed,
        weights_path=weights_path,
        materialize_device=accel_type,
        should_skip_hf_weight_load=False,
        is_peft_model=False,
        adapter_path=None,
        broadcast_from_rank0=False,
    )

    ngram = composed.ngram
    # Engram tables stay on CPU while buffers and sibling backbone live on the accelerator.
    for t in ngram.tables:
        assert t.weight.device.type == "cpu"
        if quantized:
            assert t.weight_scale.device.type == "cpu"
    assert ngram.device.type == accel_type
    assert composed.backbone.proj.weight.device.type == accel_type

    torch.manual_seed(7)
    with torch.no_grad():
        ngram.token_map.copy_(torch.arange(cfg.vocab_size, device=accel) % cfg.compressed_vocab_size)
        for t in ngram.tables:
            if quantized:
                packed, scale = quant_fp8_blockwise(
                    torch.randn(t.weight.shape, dtype=torch.bfloat16), block=(1, QUANT_BLOCK_SIZE)
                )
                t.weight.copy_(packed)
                t.weight_scale.copy_(scale)
            else:
                t.to(torch.bfloat16)
                t.weight.requires_grad_(True)

    input_ids = torch.randint(0, cfg.vocab_size, (1, 64), dtype=torch.long, device=accel)
    hash_ids = ngram.hash_ids(input_ids)
    out = ngram(input_ids)
    embeds = out["ngram_embeds"]
    assert len(embeds) == 2

    for idx, emb in enumerate(embeds):
        assert emb.device.type == accel_type
        t = ngram.tables[idx]
        ids_cpu = hash_ids[:, :, idx].cpu()
        if quantized:
            ref = dequantize_rows(F.embedding(ids_cpu, t.weight), F.embedding(ids_cpu, t.weight_scale))
            assert torch.equal(emb.cpu(), ref)
        else:
            ref = F.embedding(ids_cpu, t.weight.detach())
            assert torch.equal(emb.detach().cpu(), ref)
            t.weight.grad = None
            emb.float().sum().backward()
            assert t.weight.grad is not None and t.weight.grad.device.type == "cpu"
