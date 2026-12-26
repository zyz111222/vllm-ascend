# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU unit tests for DeepEP MegaMoE 28-core routing, weight packing, and runtime."""

from __future__ import annotations

import builtins
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend import ascend_forward_context
from vllm_ascend.ops.fused_moe import deepep_mega_moe as deepep
from vllm_ascend.ops.fused_moe import deepgemm_mega_moe as native
from vllm_ascend.ops.fused_moe import fused_moe, moe_comm_method, routed_experts
from vllm_ascend.quantization.quant_type import QuantType


@pytest.fixture(autouse=True)
def forbid_private_backend(monkeypatch):
    original = builtins.__import__

    def checked(name, *args, **kwargs):
        if name.split(".")[0] == "deep_gemm_pod":
            pytest.fail("DeepEP must not import deep_gemm_pod")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked)


@pytest.mark.parametrize("peer", [32, 36, None])
def test_heterogeneous_ep_fails_before_buffer_creation(peer):
    group = SimpleNamespace(_megamoe_cube_counts=(28, peer))
    with pytest.raises(RuntimeError, match="homogeneous"):
        moe_comm_method.resolve_mega_moe_experts_cls(group)


@pytest.mark.parametrize("cores", [28, 32, 36])
def test_ep_backend_is_resolved_once(cores):
    group = SimpleNamespace(_megamoe_cube_counts=(cores, cores), rank_in_group=0)
    with (
        patch.object(deepep, "require_deepep_mega_moe") as check,
        patch.object(moe_comm_method, "get_current_hardware_profile"),
    ):
        expected = deepep.DeepEpMegaMoEExperts if cores == 28 else native.DeepGemmExperts
        for _ in range(2):
            assert moe_comm_method.resolve_mega_moe_experts_cls(group) is expected
        assert check.call_count == int(cores == 28)


@pytest.mark.parametrize("peer", ["ImportError: DeepEP", ("fp8_fp4_mega_moe", 2048, 16, True)])
def test_ep_ranks_must_agree_on_capabilities(peer):
    group = SimpleNamespace(world_size=2, cpu_group=object())

    def gather(out, value, *, group):
        out[:] = [value, peer]

    with (
        patch.object(deepep, "_deepep_runtime_capabilities", return_value=("fp8_fp4_mega_moe", 1024, 16, True)),
        patch.object(torch.distributed, "all_gather_object", side_effect=gather),
        pytest.raises(RuntimeError, match="rank 1"),
    ):
        deepep.require_deepep_mega_moe(group)


@pytest.fixture
def experts(monkeypatch):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(use_ubatching=False),
        lora_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[3]),
    )
    group = SimpleNamespace(world_size=2, rank_in_group=0, ranks=[0, 1], cpu_group=object(), device_group=object())
    monkeypatch.setattr(native, "get_ep_group", lambda: group)
    monkeypatch.setattr(native, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(native, "get_ascend_config", lambda: SimpleNamespace(rl_config=SimpleNamespace(enabled=False)))
    monkeypatch.setattr(deepep, "get_node_count", lambda: 1)
    monkeypatch.setattr(deepep, "get_dp_group", lambda: group)
    monkeypatch.setattr(deepep, "is_forward_context_available", lambda: True)
    ctx = SimpleNamespace(additional_kwargs={"in_profile_run": True, "max_tokens_across_dp": 3})
    monkeypatch.setattr(deepep, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(deepep, "load_flashinfer_mega_gate", MagicMock())
    monkeypatch.setattr(deepep, "get_current_hardware_profile", MagicMock())
    monkeypatch.setattr(deepep.torch_npu, "get_npu_format", lambda _: 2, raising=False)
    monkeypatch.setattr(torch, "npu", MagicMock(is_current_stream_capturing=lambda: False), raising=False)
    monkeypatch.setattr(torch.distributed, "barrier", MagicMock())
    mm = MagicMock()
    mm.api._extension.return_value.api_protocol = 16
    mm.transform_weights_for_mega_moe.side_effect = lambda w1, w2, **kw: (w1, w2)
    monkeypatch.setitem(sys.modules, "deep_ep_experimental", SimpleNamespace(megamoe=mm))
    monkeypatch.setitem(sys.modules, "deep_ep_experimental.megamoe", mm)
    buf = mm.SymmBuffer.return_value
    buf.x = torch.zeros(8, 64, dtype=torch.float8_e4m3fn)
    buf.x_sf = torch.zeros(8, 2, dtype=torch.uint8)
    buf.x_fp4 = torch.zeros(8, 32, dtype=torch.int8)
    buf.x_fp4_sf = torch.zeros_like(buf.x_sf)
    buf.topk_idx = torch.empty(8, 2, dtype=torch.int32)
    buf.topk_weights = torch.empty(8, 2)
    buf.mhc_outputs.side_effect = lambda n, use_a4: dict(
        y_fp8=buf.x[:n],
        y_fp8_routed_sf=buf.x_sf[:n].view(torch.int16),
        y_fp4=buf.x_fp4[:n],
        y_routed_sf=buf.x_fp4_sf[:n].view(torch.int16),
    )

    def make(a4):
        for mod in (native, deepep):
            monkeypatch.setattr(mod, "get_current_vllm_config", lambda: config)
            monkeypatch.setattr(mod, "is_optimized_deepgemm_mega_moe_requested", lambda _: a4)
        layer = SimpleNamespace(
            router=None,
            apply_router_weight_on_input=False,
            moe_config=SimpleNamespace(
                deepgemm_packed_weights=native.DeepGemmPackedWeights(0),
                activation="silu",
                num_experts=4,
                num_logical_experts=4,
                experts_per_token=2,
                swiglu_limit=10,
            ),
            w13_weight=torch.zeros(2, 128, 32, dtype=torch.uint8),
            w13_weight_scale=torch.zeros(2, 128, 2, dtype=torch.uint8),
            w2_weight=torch.zeros(2, 64, 32, dtype=torch.uint8),
            w2_weight_scale=torch.zeros(2, 64, 2, dtype=torch.uint8),
        )
        return deepep.DeepEpMegaMoEExperts(layer)

    return make


@pytest.mark.parametrize("a4", [False, True])
def test_profile_quantizes_missing_mx_and_reuses_direct_outputs(experts, a4, monkeypatch):
    backend = experts(a4)
    name = "fp4_fp4_mega_moe" if a4 else "fp8_fp4_mega_moe"
    assert deepep._deepep_runtime_capabilities()[:3] == (name, 8, 16)
    x = torch.zeros(3, 64, dtype=torch.bfloat16)
    ids, weights = torch.zeros(3, 2, dtype=torch.int32), torch.ones(3, 2)

    def quantize(x, *, dst_type):
        width = 64 if dst_type == torch.float8_e4m3fn else 32
        return torch.full((3, width), 5, dtype=torch.uint8), torch.full((3, 2), 7, dtype=torch.uint8)

    quant = MagicMock(side_effect=quantize)
    monkeypatch.setattr(native.torch_npu, "float4_e2m1fn_x2", object(), raising=False)
    monkeypatch.setattr(native.torch_npu, "npu_dynamic_mx_quant", quant, raising=False)
    backend.apply(object(), x, weights, ids, prequantized_mx=None)
    assert quant.call_count == 1 + int(a4)
    outputs = backend.mx_activation_output(x)
    assert len(outputs) == (4 if a4 else 2)
    for tensor, value in zip(outputs, (5, 7, 5, 7)):
        assert torch.all(tensor.view(torch.uint8) == value)
    quant.reset_mock()
    backend.apply(object(), x, weights, ids, prequantized_mx=outputs)
    quant.assert_not_called()
    with pytest.raises(RuntimeError, match="outside"):
        backend.apply(object(), x, weights, ids, prequantized_mx=(outputs[0].clone(), *outputs[1:]))


def test_padding_reuses_dp_or_reduces_once_per_step(experts):
    backend = experts(False)
    ctx = deepep.get_forward_context().additional_kwargs
    backend.max_tokens = 10240
    backend._prepared_bs = deepep._collect_prepare_bs(deepep.get_current_vllm_config(), backend.max_tokens)
    with patch.object(torch.distributed, "all_reduce") as reduce:
        assert backend._resolve_pad_bs(7, capturing=True) == 7
        assert backend._resolve_pad_bs(2, capturing=False) == 3
        reduce.assert_not_called()
        ctx.clear()
        for _ in range(40):
            assert backend._resolve_pad_bs(4096, capturing=False) == 4096
        reduce.assert_called_once()
        ctx.clear()
        reduce.side_effect = lambda t, **kw: t.fill_(4097)
        assert backend._resolve_pad_bs(4096, capturing=False) == 8192
        assert reduce.call_count == 2


@pytest.mark.parametrize("use_a4", [False, True])
def test_hash_router_forwards_the_same_mhc_outputs_to_deepep(monkeypatch, use_a4):
    x = torch.zeros((3, 256), dtype=torch.bfloat16)
    logits = torch.zeros((3, 384))
    input_ids = torch.arange(3)
    ids = torch.zeros((3, 6), dtype=torch.int32)
    weights = torch.ones((3, 6))
    mx = tuple(torch.empty(0) for _ in range(4 if use_a4 else 2))
    backend = SimpleNamespace(supports_standard_topk_mx_input=True)
    backend.mx_activation_output = MagicMock(return_value=mx)
    backend.apply = MagicMock(return_value=SimpleNamespace(routed_out=x))
    ctx = SimpleNamespace(in_profile_run=False, moe_comm_type=ascend_forward_context.MoECommType.FUSED_MC2)
    monkeypatch.setattr(fused_moe, "_EXTRA_CTX", ctx)
    monkeypatch.setattr(routed_experts, "_EXTRA_CTX", ctx)
    monkeypatch.setattr(routed_experts, "get_forward_context", lambda: SimpleNamespace())
    monkeypatch.setattr(fused_moe, "super_kernel_scope", lambda *a, **kw: nullcontext())
    comm = MagicMock()
    comm.prepare.return_value = SimpleNamespace(
        hidden_states=x, router_logits=logits, mc2_mask=None, padded_hidden_states_shape=x.shape, pertoken_scale=None
    )
    comm.finalize.return_value = x
    monkeypatch.setattr(routed_experts, "get_moe_comm_method", lambda *_: comm)
    layer = SimpleNamespace(
        layer_name="moe",
        _deepgemm_mega_moe=backend,
        can_use_mega_gate=lambda *_: False,
        mix_placement=False,
        enable_npugraph_ex_static_kernel=False,
        moe_config=SimpleNamespace(is_sequence_parallel=False, deepgemm_mega_moe=True),
        quant_type=QuantType.W4A8MXFP,
        router=SimpleNamespace(eplb_state=None),
        _can_route_on_owner=lambda *_: False,
        _select_experts=MagicMock(return_value=(weights, ids)),
        return_with_event=False,
    )
    layer.forward_impl = lambda **kw: (
        routed_experts.AscendRoutedExperts._forward_with_preselected_comm(layer, topk_after=None, **kw),
        None,
    )
    runner = SimpleNamespace(
        routed_experts=layer,
        moe_config=SimpleNamespace(tp_group=SimpleNamespace(world_size=1)),
        _megamoe_shared_expert_fused=True,
        is_internal_router=True,
        gate=object(),
        ascend_shared_experts=None,
        _sequence_parallel_context=nullcontext,
        _sync_router_routed_scaling_factor=MagicMock(),
        _compute_router_logits=MagicMock(return_value=logits),
    )
    assert fused_moe.AscendMoERunner.mega_mhc_mx_output(runner, x) is mx
    out = fused_moe.AscendMoERunner._forward_impl(runner, x, x, x, input_ids, prequantized_mx=mx)
    assert out[1] is x
    runner._compute_router_logits.assert_called_once_with(x, x)
    layer._select_experts.assert_called_once_with(
        hidden_states=x, router_logits=logits, enable_force_load_balance=False, input_ids=input_ids
    )
    backend.apply.assert_called_once_with(layer, x, weights, ids, gate=None, prequantized_mx=mx, image_token_mask=None)
    ctx.in_profile_run = True
    assert fused_moe.AscendMoERunner.mega_mhc_mx_output(runner, x) is None
    ctx.in_profile_run = False
    ctx.draft_moe_comm_types = {"moe": ascend_forward_context.MoECommType.ALLGATHER}
    assert fused_moe.AscendMoERunner.mega_mhc_mx_output(runner, x) is None
