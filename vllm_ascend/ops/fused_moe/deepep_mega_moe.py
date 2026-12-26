# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DeepEP MegaMoE for homogeneous 28-core EP groups."""

from bisect import bisect_left
from functools import partial

import torch
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.distributed import get_dp_group
from vllm.distributed.parallel_state import get_node_count, in_the_same_node_as
from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_ascend.ascend_config import is_optimized_deepgemm_mega_moe_requested
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import _BaseMegaMoEExperts
from vllm_ascend.third_party.flashinfer import load_flashinfer_mega_gate

_PREWEIGHT_MAX_TOKENS = 1024
_STANDARD_DECODE_BATCH_SIZES = (1, 4, 8, 16, 32, 64, 96, 128, 192, 256)


def _deepep_runtime_capabilities() -> tuple[str, int, int, bool]:
    """Check the selected Python and native entry points before any buffer collective."""
    if not get_current_hardware_profile().supports(HardwareCapability.DEEPGEMM_MEGA_MOE):
        raise RuntimeError("The hardware profile does not support MegaMoE")
    from deep_ep_experimental import megamoe as mm
    from deep_ep_experimental.megamoe import api

    load_flashinfer_mega_gate()
    config = get_current_vllm_config()
    use_a4 = is_optimized_deepgemm_mega_moe_requested(config)
    capacity = config.scheduler_config.max_num_batched_tokens
    kernel = "fp4_fp4_mega_moe" if use_a4 else "fp8_fp4_mega_moe"
    # The Python package also ships with wheels built without the inference extension.
    # TODO(Ascend/DeepEP#66): remove the read-only probe when DeepEP publishes a native capability API.
    extension = api._extension()
    if not extension.quantized_enabled:
        raise RuntimeError("DeepEP MegaMoE was built without quantized inference")
    for obj, name in (
        (mm, kernel),
        (mm, "transform_weights_for_mega_moe"),
        (mm.SymmBuffer, "prepare"),
        (mm.SymmBuffer, "mhc_outputs"),
        (extension, "buffer_size"),
    ):
        if not callable(getattr(obj, name, None)):
            raise RuntimeError(f"DeepEP MegaMoE is missing {name}")
    return kernel, capacity, extension.api_protocol, bool(extension.ll_device_supported())


def require_deepep_mega_moe(group) -> None:
    # A local import error must not strand peers in all_gather_object or SymmBuffer.
    try:
        local = _deepep_runtime_capabilities()
    except Exception as exc:
        local = f"{type(exc).__name__}: {exc}"
    reports = [None] * group.world_size
    torch.distributed.all_gather_object(reports, local, group=group.cpu_group)
    if any(isinstance(report, str) or report != reports[0] for report in reports):
        details = ", ".join(f"rank {rank}: {report}" for rank, report in enumerate(reports))
        raise RuntimeError(f"28-core DeepEP MegaMoE is unavailable or inconsistent across EP ranks ({details})")


def _ensure_nd(tensor: torch.Tensor) -> torch.Tensor:
    tensor = tensor.contiguous()
    get_fmt = getattr(torch_npu, "get_npu_format", None)
    if callable(get_fmt) and get_fmt(tensor) != 2:
        tensor = torch_npu.npu_format_cast(tensor, 2).contiguous()
    return tensor


def _nd_pair(pair, shared, a4):
    weight, scale = pair
    data = _ensure_nd(weight.detach().unsqueeze(0) if shared else weight.detach().contiguous().view(torch.uint8))
    n, rows, k = data.shape
    groups = k * (1 if shared else 2) // 32
    shape = (n, rows, groups) if a4 else (n, rows, groups // 2, 2)
    scales = _ensure_nd(scale.detach().contiguous().view(torch.uint8).reshape(shape))
    return data, scales.view(torch.float8_e8m0fnu)


def _collect_prepare_bs(config, max_tokens: int) -> list[int]:
    capture = getattr(config.compilation_config, "cudagraph_capture_sizes", None) or ()
    sizes = {*_STANDARD_DECODE_BATCH_SIZES, *capture, max_tokens}
    sizes.update(1 << n for n in range(9, max_tokens.bit_length()))
    return sorted(size for size in sizes if 0 < size <= max_tokens)


def _resolve_ranks_per_node(group) -> int:
    # Each DP worker can see just its own NPU. LL needs the number of EP peers
    # on the same node, irrespective of the worker's device visibility.
    if get_node_count() == 1:
        return group.world_size
    ranks_per_node = sum(in_the_same_node_as(group.cpu_group))
    if ranks_per_node <= 0 or group.world_size % ranks_per_node != 0:
        return 0
    return ranks_per_node


class DeepEpMegaMoEExperts(_BaseMegaMoEExperts):
    supports_standard_topk_mx_input = True

    def __init__(self, layer):
        super().__init__(layer)
        from deep_ep_experimental import megamoe as mm

        a4 = self.use_activation_4bit
        self.mega_gate = load_flashinfer_mega_gate()
        self.kernel = mm.fp4_fp4_mega_moe if a4 else mm.fp8_fp4_mega_moe

        def pack(first, second, shared=False):
            layout = "a4w4_nd" if a4 else ("auto" if shared else "tiled")
            options = {} if a4 else {"keep_planar": False}
            return mm.transform_weights_for_mega_moe(
                _nd_pair(first, shared, a4), _nd_pair(second, shared, a4), shared=shared, layout=layout, **options
            )

        self._w13, self._w2 = pack((layer.w13_weight, layer.w13_weight_scale), (layer.w2_weight, layer.w2_weight_scale))
        shared, l1, l2 = self._prepare_shared_weights(layer, partial(pack, shared=True))
        self.shared_l1_weights, self.shared_l2_weights = l1, l2
        self._prepared_bs = _collect_prepare_bs(get_current_vllm_config(), self.max_tokens)
        shape = self.num_experts, self.max_tokens, self.topk, self.hidden, self.intermediate
        key = (*shape, self.num_shared_experts, a4)
        buffers = vars(self._group).setdefault("_deepep_mega_moe_buffers", {})
        if key not in buffers:
            buffers[key] = self._create_buffer(mm, shape)
        self.buffer, self._dummy_topk_ids, self._gate_ids_i64 = buffers[key]
        self.input_fp8 = self.buffer.x
        self.input_scale = self.buffer.x_sf.view(torch.uint8).view(torch.int16)
        self.topk_ids, self.topk_weights = self.buffer.topk_idx, self.buffer.topk_weights
        layer.w13_weight.data, layer.w13_weight_scale.data = self._w13[:2]
        layer.w2_weight.data, layer.w2_weight_scale.data = self._w2[:2]
        self._bind_shared_experts(shared, l1, l2)

    @torch.no_grad()
    def _create_buffer(self, mm, shape):
        group = self._group
        buffer = mm.SymmBuffer(
            group.device_group,
            *shape,
            num_shared_experts=self.num_shared_experts,
            mma_type="fp4xfp4" if self.use_activation_4bit else "fp8xfp4",
            ranks_per_node=_resolve_ranks_per_node(group),
            route_weight_before_quant=self.max_tokens <= _PREWEIGHT_MAX_TOKENS,
            variable_token_counts=False,
        )
        for batch_size in self._prepared_bs:
            buffer.prepare(batch_size)
        torch.npu.synchronize()
        torch.distributed.barrier(group=group.cpu_group)
        self.buffer = buffer
        ids = torch.arange(self.max_tokens * self.topk, dtype=torch.int32, device="cpu").view(-1, self.topk)
        self._dummy_topk_ids = ((ids + group.rank_in_group * self.topk) % self.num_experts).to(buffer.x.device)
        self._pad_tail_slots(0, 1)
        self._launch(buffer.x.new_empty((1, self.hidden), dtype=torch.bfloat16))
        torch.npu.synchronize()
        torch.distributed.barrier(group=group.cpu_group)
        return buffer, self._dummy_topk_ids, torch.empty_like(buffer.topk_idx, dtype=torch.int64)

    def _resolve_pad_bs(self, count: int, capturing: bool) -> int:
        if capturing:
            return count
        # ForwardContext owns this cache for exactly one step, including profile runs.
        ctx = get_forward_context().additional_kwargs if is_forward_context_available() else {}
        cache = ctx.setdefault("_deepep_max_tokens", {})
        key = (id(self._group), count)
        if key not in cache:
            max_c = ctx.get("max_tokens_across_dp")
            if max_c is None or self._group.ranks != get_dp_group().ranks:
                local = torch.tensor([count], dtype=torch.int64, device="cpu")
                torch.distributed.all_reduce(local, op=torch.distributed.ReduceOp.MAX, group=self._group.cpu_group)
                max_c = int(local.item())
            cache[key] = max_c
        max_c = cache[key]
        if not count <= max_c <= self.max_tokens:
            raise ValueError(f"Invalid EP maximum {max_c} for {count} local tokens and capacity {self.max_tokens}")
        return self._prepared_bs[bisect_left(self._prepared_bs, max_c)] if max_c else 0

    def _pad_tail_slots(self, count: int, pad_bs: int) -> None:
        self.buffer.x[count:pad_bs].zero_()
        self.buffer.x_sf[count:pad_bs].view(torch.uint8).fill_(127)
        if self.use_activation_4bit:
            self.buffer.x_fp4[count:pad_bs].zero_()
            self.buffer.x_fp4_sf[count:pad_bs].view(torch.uint8).fill_(127)
        self.buffer.topk_idx[count:pad_bs].copy_(self._dummy_topk_ids[count:pad_bs])
        self.buffer.topk_weights[count:pad_bs].zero_()

    def _launch(self, kernel_out):
        self.kernel(
            kernel_out,
            self._w13,
            self._w2,
            self.buffer,
            shared_l1_weights=self.shared_l1_weights,
            shared_l2_weights=self.shared_l2_weights,
            cumulative_local_expert_recv_stats=self.expert_tokens,
            activation_clamp=self.activation_clamp,
        )

    def apply(self, layer, x, topk_weights, topk_ids, *, gate=None, prequantized_mx=None, image_token_mask=None):
        from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult

        count = x.shape[0]
        pad_bs = self._resolve_pad_bs(count, torch.npu.is_current_stream_capturing())
        out = torch.empty((pad_bs, self.hidden), dtype=torch.bfloat16, device=x.device)
        if count:
            self._stage_activations(x, count, prequantized_mx, gate)
            self._stage_routing(layer, x, count, topk_weights, topk_ids, gate, image_token_mask)
        if pad_bs > count:
            self._pad_tail_slots(count, pad_bs)
        if self.expert_tokens is not None:
            self.expert_tokens.zero_()
        if pad_bs:
            self._launch(out)
        return FusedExpertsResult(routed_out=out[:count], expert_tokens=self.expert_tokens)
