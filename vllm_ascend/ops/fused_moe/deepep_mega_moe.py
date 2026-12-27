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
from vllm_ascend.third_party.deepgemm import load_deepgemm_mega_gate

_PREWEIGHT_MAX_TOKENS = 1024
_STANDARD_DECODE_BATCH_SIZES = (1, 4, 8, 16, 32, 64, 96, 128, 192, 256)


def _deepep_runtime_capabilities() -> tuple[str, int, int, bool, bool]:
    """Check the selected Python and native entry points before any buffer collective."""
    if not get_current_hardware_profile().supports(HardwareCapability.DEEPGEMM_MEGA_MOE):
        raise RuntimeError("The hardware profile does not support MegaMoE")
    from deep_ep_experimental import megamoe as mm  # type: ignore[import-not-found]
    from deep_ep_experimental.megamoe import api  # type: ignore[import-not-found]

    load_deepgemm_mega_gate()
    config = get_current_vllm_config()
    use_a4 = is_optimized_deepgemm_mega_moe_requested(config)
    capacity = config.scheduler_config.max_num_batched_tokens
    draft = _dspark_config(config)
    if draft is not None:
        # Probe the view API on every rank before any rank enters its constructor.
        from vllm_ascend.ops.fused_moe.deepep_mega_moe_buffer import DSparkBuffers  # noqa: F401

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
    if not use_a4:
        for name in (
            "_interleave_gate_up_128",
            "_tilepack_fp4_for_nz_cast",
            "_cast_fp4_nz",
            "_check_fp4_weight_format",
            "_pack_weight_scale_blocks",
            "_RoutedWeightPair",
        ):
            if not callable(getattr(api, name, None)):
                raise RuntimeError(f"DeepEP MegaMoE is missing {name}")
    return kernel, capacity, extension.api_protocol, bool(extension.ll_device_supported()), draft is not None


def require_deepep_mega_moe(group) -> None:
    # A local import error must not strand peers in all_gather_object or SymmBuffer.
    local: tuple[str, int, int, bool, bool] | str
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


@torch.inference_mode(False)
def _pack_tiled_projection(pair, *, gate_up):
    """Bound the temporary size of DeepEP #66's expert-local FP4 tilepack.

    A 48-expert gate/up projection occupies 540 MiB. The standard transform
    holds several copies during tile packing. Rearrange a few experts at
    a time, then run the same NZ cast and scale transform on the full layer.
    """
    from deep_ep_experimental.megamoe import api

    weight, scale = pair
    tiled = torch.empty_like(weight)
    for src, dst in zip(weight.split(8), tiled.split(8)):
        if gate_up:
            src = api._interleave_gate_up_128(src)
        dst.copy_(api._tilepack_fp4_for_nz_cast(src))
    packed = api._cast_fp4_nz(tiled)
    api._check_fp4_weight_format(packed, "l1_weights" if gate_up else "l2_weights")
    if gate_up:
        scale = api._interleave_gate_up_128(scale.view(torch.uint8)).view(torch.float8_e8m0fnu)
    return api._RoutedWeightPair(
        (packed, api._pack_weight_scale_blocks(scale)), tiled=True, fused=True if gate_up else None
    )


def _dspark_config(config):
    spec = getattr(config, "speculative_config", None)
    if spec is not None and getattr(spec, "method", None) == "dspark":
        draft = spec.draft_model_config.hf_text_config
        if getattr(draft, "dspark_n_routed_experts", None) is not None:
            return draft
    return None


def _dspark_shape(config, target):
    draft = _dspark_config(config)
    if draft is None:
        return None
    _, capacity, _, hidden, intermediate = target
    # Context tokens only update WKV. Draft MoE sees one fixed-size query
    # block per request. Two full preweight buckets keep prefill on the
    # same MTE path (>1024) without reserving another prompt-sized window.
    if capacity > _PREWEIGHT_MAX_TOKENS:
        queries = config.scheduler_config.max_num_seqs * config.speculative_config.num_speculative_tokens
        capture = config.compilation_config.cudagraph_capture_sizes or ()
        capacity = min(capacity, max(2 * _PREWEIGHT_MAX_TOKENS, queries, *capture))
    return draft.n_routed_experts, capacity, draft.num_experts_per_tok, hidden, intermediate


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
        self.mega_gate = load_deepgemm_mega_gate()
        self.kernel = mm.fp4_fp4_mega_moe if a4 else mm.fp8_fp4_mega_moe

        def pack(first, second, shared=False):
            if not shared and not a4 and first[0].shape[0] > 8:
                return (
                    _pack_tiled_projection(_nd_pair(first, False, False), gate_up=True),
                    _pack_tiled_projection(_nd_pair(second, False, False), gate_up=False),
                )
            layout = "a4w4_nd" if a4 else ("auto" if shared else "tiled")
            options = {} if a4 else {"keep_planar": False}
            return mm.transform_weights_for_mega_moe(
                _nd_pair(first, shared, a4), _nd_pair(second, shared, a4), shared=shared, layout=layout, **options
            )

        self._w13, self._w2 = pack((layer.w13_weight, layer.w13_weight_scale), (layer.w2_weight, layer.w2_weight_scale))
        shared, l1, l2 = self._prepare_shared_weights(layer, partial(pack, shared=True))
        self.shared_l1_weights, self.shared_l2_weights = l1, l2
        shape = self.num_experts, self.max_tokens, self.topk, self.hidden, self.intermediate
        key = (*shape, self.num_shared_experts, a4)
        buffers = vars(self._group).setdefault("_deepep_mega_moe_buffers", {})
        if key not in buffers:
            buffers[key] = self._create_buffer(mm, shape)
        self.buffer, self._dummy_topk_ids, self._gate_ids_i64, self._prepared_bs = buffers[key]
        self.max_tokens = self._prepared_bs[-1]
        self.input_fp8 = self.buffer.x
        self.input_scale = self.buffer.x_sf.view(torch.uint8).view(torch.int16)
        self.topk_ids, self.topk_weights = self.buffer.topk_idx, self.buffer.topk_weights
        layer.w13_weight.data, layer.w13_weight_scale.data = self._w13[:2]
        layer.w2_weight.data, layer.w2_weight_scale.data = self._w2[:2]
        self._bind_shared_experts(shared, l1, l2)

    @torch.no_grad()
    def _create_buffer(self, mm, shape):
        group = self._group
        config = get_current_vllm_config()
        options = dict(
            num_shared_experts=self.num_shared_experts,
            mma_type="fp4xfp4" if self.use_activation_4bit else "fp8xfp4",
            ranks_per_node=_resolve_ranks_per_node(group),
            route_weight_before_quant=self.max_tokens <= _PREWEIGHT_MAX_TOKENS,
            variable_token_counts=False,
        )
        owner = getattr(group, "_deepep_dspark_buffers", None)
        if owner is None:
            draft = _dspark_shape(config, shape)
            if draft is not None and (draft[0], draft[2]) != (shape[0], shape[2]):
                from vllm_ascend.ops.fused_moe.deepep_mega_moe_buffer import DSparkBuffers

                owner = DSparkBuffers(group.device_group, (shape, draft), **options)
                group._deepep_dspark_buffers = owner
        if owner is None:
            buffer = mm.SymmBuffer(group.device_group, *shape, **options)
        else:
            matches = [s for s in owner.buffers if s[0] == shape[0] and s[2:] == shape[2:]]
            if len(matches) != 1 or owner.options != options:
                raise ValueError(f"Unexpected DeepEP target or DSpark configuration: {shape}, {options}")
            buffer = owner.buffers[matches[0]]
        self._prepared_bs = _collect_prepare_bs(config, buffer.num_max_tokens_per_rank if owner else self.max_tokens)
        for batch_size in self._prepared_bs:
            buffer.prepare(batch_size)
        torch.npu.synchronize()
        torch.distributed.barrier(group=group.cpu_group)
        self.buffer = buffer
        ids = torch.arange(self._prepared_bs[-1] * self.topk, dtype=torch.int32, device="cpu").view(-1, self.topk)
        self._dummy_topk_ids = ((ids + group.rank_in_group * self.topk) % self.num_experts).to(buffer.x.device)
        self._pad_tail_slots(0, 1)
        self._launch(buffer.x.new_empty((1, self.hidden), dtype=torch.bfloat16))
        torch.npu.synchronize()
        torch.distributed.barrier(group=group.cpu_group)
        return buffer, self._dummy_topk_ids, torch.empty_like(buffer.topk_idx, dtype=torch.int64), self._prepared_bs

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
