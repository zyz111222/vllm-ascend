# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU unit tests for FlashInfer Ascend 3-op MLA decode routing and varlen safety."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.attention import dsa_v41_flashmla
from vllm_ascend.device import device_config
from vllm_ascend.models.deepseek_v41 import flashinfer_mla_3op as fi3op
from vllm_ascend.models.deepseek_v41 import model as dsv41_model
from vllm_ascend.third_party import flashinfer


@pytest.fixture(autouse=True)
def _reset_fi3op_state():
    fi3op.load_flashinfer_mla_3op.cache_clear()
    yield
    fi3op.load_flashinfer_mla_3op.cache_clear()


@pytest.mark.parametrize("cores", [32, 36])
def test_other_cores_do_not_probe_flashinfer(cores):
    with patch.object(flashinfer, "import_module") as loader:
        assert not fi3op.should_use_flashinfer_mla_3op(cores)
        loader.assert_not_called()


def test_unknown_core_count_cannot_select_a_decode_backend():
    with patch.object(fi3op, "get_npu_cube_core_num", return_value=None), pytest.raises(RuntimeError, match="Cube"):
        fi3op.should_use_flashinfer_mla_3op()


@pytest.mark.parametrize("cores", [28, 32, 36, None])
def test_cube_core_probe(cores):
    with patch.object(torch, "npu", create=True) as npu:
        npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=cores)
        assert device_config.get_npu_cube_core_num() == cores
        assert device_config.is_28_cube_core_device() is (cores == 28)


@pytest.mark.parametrize("missing", ["mla_prolog_950", "mixed_quant_sparse_flash_mla", "mla_epilogue_950"])
def test_decode_requires_compatible_public_ops(missing):
    def attention(
        *args,
        cmp_ratio,
        ori_mask_mode,
        cmp_mask_mode,
        ori_win_left,
        ori_win_right,
        layout_q,
        layout_kv,
        softmax_scale,
        backend,
        return_softmax_lse,
    ):
        pass

    ops = SimpleNamespace(
        mla_prolog_950=lambda *a, norm_eps: None,
        mixed_quant_sparse_flash_mla=attention,
        mla_epilogue_950=lambda *a, out, backend: None,
    )
    with patch.object(flashinfer, "import_module", return_value=ops):
        assert fi3op.should_use_flashinfer_mla_3op(28)
        fi3op.load_flashinfer_mla_3op.cache_clear()
        setattr(ops, missing, lambda x: x)
        with pytest.raises(RuntimeError, match=missing):
            fi3op.should_use_flashinfer_mla_3op(28)

        delattr(ops, missing)
        with pytest.raises(RuntimeError, match=missing):
            fi3op.should_use_flashinfer_mla_3op(28)


@pytest.mark.parametrize("bad_ops", [SimpleNamespace(), SimpleNamespace(mega_gate=lambda x: x)])
def test_gate_requires_public_output_and_bias_arguments(bad_ops):
    def gate(*a, bias, image_bias, image_token_mask, out):
        pass

    with patch.object(flashinfer, "import_module", return_value=SimpleNamespace(mega_gate=gate)):
        flashinfer.load_flashinfer_mega_gate.cache_clear()
        assert flashinfer.load_flashinfer_mega_gate() is gate
        flashinfer.load_flashinfer_mega_gate.cache_clear()
    with (
        patch.object(flashinfer, "import_module", return_value=bad_ops),
        pytest.raises(RuntimeError, match="mega_gate"),
    ):
        flashinfer.load_flashinfer_mega_gate()


@pytest.mark.parametrize("inference", [False, True])
def test_weight_preparation_reuses_regular_contiguous_storage(inference):
    with torch.inference_mode(inference):
        linear = SimpleNamespace(
            weight=torch.zeros(8, 128, dtype=torch.uint8), weight_scale=torch.ones(8, 4, dtype=torch.uint8)
        )
    w, s = fi3op._extract_weight_and_scale(linear, 8, 128)
    for result, src in ((w, linear.weight), (s, linear.weight_scale)):
        assert (result.data_ptr() != src.data_ptr()) is inference
        assert not result.is_inference()


@pytest.mark.parametrize(
    ("q_lens_in", "seq_lens_in", "expected_eff", "expected_cu"),
    [
        ([6, 1], [4, 10], [6, 10], [0, 6, 16]),
        ([5, 3], [2, 2], [5, 3], [0, 5, 8]),
        ([1, 6], [12, 3], [12, 6], [0, 12, 18]),
    ],
)
def test_non_uniform_per_request_clamp(q_lens_in, seq_lens_in, expected_eff, expected_cu):
    cu_q = torch.tensor([0, q_lens_in[0], sum(q_lens_in)], dtype=torch.int32)
    seq_lens = torch.tensor(seq_lens_in, dtype=torch.int32)
    step_cache: dict = {}

    q_lens = fi3op._get_query_lens(cu_q, len(q_lens_in), step_cache)
    cu_kv, eff_kv = fi3op._get_cu_seqlens(seq_lens, len(q_lens_in), step_cache, min_lens=q_lens)

    assert q_lens.tolist() == q_lens_in
    assert eff_kv.tolist() == expected_eff
    assert cu_kv.tolist() == expected_cu


def test_query_buffers_are_shared_only_inside_one_step():
    cu = torch.tensor([0, 6, 7], dtype=torch.int32)
    step = {}
    first = fi3op._get_query_lens(cu, 2, step)
    assert first is fi3op._get_query_lens(cu, 2, step)
    cu[1] = 1
    second = fi3op._get_query_lens(cu, 2, {})
    assert first.tolist() == [6, 1]
    assert second.tolist() == [1, 6]


@pytest.mark.parametrize("starts", [[0, 6, 7], [0, 1, 7], [0, 5, 8], [0, 6, 12]])
@pytest.mark.parametrize("compressed", [False, True])
def test_sparse_mla_receives_device_offsets_and_returns_attention(starts, compressed):
    tokens = starts[-1]
    cu_q = torch.tensor(starts, dtype=torch.int32)
    swa = SimpleNamespace(
        num_reqs=2,
        query_start_loc=cu_q,
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        seq_lens=torch.tensor([4, 2], dtype=torch.int32),
    )
    long = SimpleNamespace(block_table=swa.block_table, cache_seq_lens=torch.tensor([2, 1], dtype=torch.int32))
    metadata = SimpleNamespace(swa=swa, attention=long)
    impl = SimpleNamespace(role=SimpleNamespace(compress_ratio=2))
    attn = SimpleNamespace(_fi3op_sinks=torch.zeros(64), window_size=128, softmax_scale=0.125)
    q = torch.empty((tokens, 64, 512), dtype=torch.bfloat16)
    selected = torch.zeros((tokens, 4), dtype=torch.int32) if compressed else None
    lengths = torch.ones(tokens, dtype=torch.int32) if compressed else None
    cache = torch.empty((2, 128, 1, 528), dtype=torch.uint8)
    cmp = torch.empty((2, 128, 1, 288), dtype=torch.uint8) if compressed else None
    sparse = MagicMock(return_value=(q, torch.empty(0)))
    with (
        patch.object(fi3op, "load_flashinfer_mla_3op", return_value=(None, sparse, None)),
        patch.object(fi3op, "is_forward_context_available", return_value=True),
        patch.object(fi3op, "get_forward_context", return_value=SimpleNamespace(additional_kwargs={})),
        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("query offsets must stay on device")),
    ):
        assert fi3op.decode_attention(impl, attn, q, metadata, cache, cmp, selected, lengths) is q
        first_view = sparse.call_args.args[6]
        assert first_view is not cu_q
        assert fi3op.decode_attention(impl, attn, q, metadata, cache, cmp, selected, lengths) is q
    args, kwargs = sparse.call_args
    assert args[6] is not first_view
    assert args[6].data_ptr() == cu_q.data_ptr()
    assert args[10].tolist() == [max(4, starts[1]), max(2, tokens - starts[1])]
    assert args[13] is attn._fi3op_sinks
    assert kwargs["backend"] == "catlass_dsl" and kwargs["ori_mask_mode"] == 4
    assert kwargs["cmp_ratio"] == (2 if compressed else 1)
    assert (args[2] is None) == (not compressed)


@pytest.mark.parametrize("draft,decode", [(True, True), (False, False)])
def test_prefill_and_draft_skip_flashinfer(draft, decode):
    projector = SimpleNamespace(
        support_fp8_attention=True, n_local_groups=8, wo_a=SimpleNamespace(weight_scale=object())
    )
    with (
        patch.object(dsa_v41_flashmla, "_supports_deepgemm_fused_wo", return_value=False),
        patch.object(dsa_v41_flashmla, "is_pd_decode_recompute_scheduler_enabled", return_value=decode),
        patch.object(fi3op, "should_use_flashinfer_mla_3op") as select,
    ):
        dsa_v41_flashmla.AscendDSAV41FlashMLAImpl.configure_output_projection(
            projector, object(), is_native_flashmla_draft=draft
        )
        select.assert_not_called()
    assert projector._use_flashinfer_3op is False


def test_28_core_decode_never_switches_to_native_when_weights_are_missing(monkeypatch):
    impl = object.__new__(dsa_v41_flashmla.AscendDSAV41FlashMLAImpl)
    swa = SimpleNamespace(num_prefills=0, num_decodes=2, num_actual_reqs=2, num_reqs=2)
    projector = SimpleNamespace(
        _use_flashinfer_3op=True,
        wo_a=SimpleNamespace(_fi3op_wo_scale=object()),
        wo_b=SimpleNamespace(_fi3op_wo_scale=object()),
    )
    attn = SimpleNamespace(
        dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=projector)), _fi3op_wqa=torch.empty(1), v41_impl=impl
    )
    for field in ("wqb", "wkv", "sa", "sb", "skv", "gamma_qr", "gamma_kv", "sinks"):
        setattr(attn, f"_fi3op_{field}", object())
    monkeypatch.setattr(impl, "_get_layer_metadata", lambda _: SimpleNamespace(swa=swa))
    monkeypatch.setattr(dsv41_model, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(dsv41_model, "get_forward_context", lambda: SimpleNamespace(attn_metadata={}))
    decoder = SimpleNamespace(self_attn=attn)
    use_row = dsv41_model.DeepseekV41DecoderLayer._uses_row_scale_qkv
    x = torch.empty((4, 16), dtype=torch.bfloat16)
    assert use_row(decoder, x)
    assert not use_row(decoder, x.half())
    swa.num_prefills = 1
    assert not use_row(decoder, x)
    swa.num_decodes = 0
    assert not use_row(decoder, x)
    swa.num_decodes = 2
    swa.num_prefills = 0
    del projector.wo_b._fi3op_wo_scale
    with pytest.raises(RuntimeError, match="wo_b"):
        use_row(decoder, x)
    del attn._fi3op_skv
    with pytest.raises(RuntimeError, match="skv"):
        use_row(decoder, x)
    del attn._fi3op_wqa
    with pytest.raises(RuntimeError, match="QKV"):
        use_row(decoder, x)
    swa.is_runtime_idle_dp = True
    assert not use_row(decoder, x)
    swa.is_runtime_idle_dp = False
    attn.is_native_flashmla_draft = True
    assert not use_row(decoder, x)


def test_epilogue_writes_to_given_output():
    projector = SimpleNamespace(wo_a=MagicMock(), wo_b=MagicMock())
    epilogue = MagicMock()
    out = torch.empty(2, 5120, dtype=torch.bfloat16)
    rope = torch.empty(2, 64)
    with patch.object(fi3op, "load_flashinfer_mla_3op", return_value=(None, None, epilogue)):
        fi3op.project_wo(projector, torch.empty(2, 64, 512), rope, rope, out)
    assert epilogue.call_args.kwargs["out"] is out
    assert epilogue.call_args.kwargs["backend"] == "catlass_dsl"


@pytest.mark.parametrize("index_source,fused", [(False, False), (True, True)])
def test_packed_prolog_preserves_indexer_qr(index_source, fused):
    hidden = torch.zeros(7, 5120, dtype=torch.bfloat16)
    fp8 = hidden.to(torch.float8_e4m3fn)
    scale = torch.zeros(7, 80, dtype=torch.int16)
    slots = torch.arange(7, dtype=torch.int32)
    rope = torch.zeros(7, 64)
    impl = SimpleNamespace(role=SimpleNamespace(is_index_source=index_source))
    attn = MagicMock()
    attn._fi3op_norm_eps = 1e-6
    attn.indexer.fused_prologue_qw = object() if fused else None
    attn.dsa_attn.swa_cache_layer.kv_cache = torch.zeros(128, dtype=torch.uint8)
    qr = torch.empty(7, 1280, dtype=torch.float8_e4m3fn)
    q = torch.empty(7, 1, 512, dtype=torch.bfloat16)
    descale = torch.zeros(7, 40, dtype=torch.float8_e8m0fnu)
    prolog = MagicMock(return_value=(q, qr, descale))
    with (
        patch.object(fi3op, "load_flashinfer_mla_3op", return_value=(prolog, None, None)),
        patch.object(fi3op.torch_npu, "npu_dynamic_mx_quant") as quantize,
    ):
        out, out_qr = fi3op.project_decode_qkv(
            impl, attn, hidden, rope, rope, SimpleNamespace(flashmla_write_slots=slots), packed_input=(fp8, scale)
        )
    assert out is q
    quantize.assert_not_called()
    if index_source:
        assert out_qr[0] is qr
        assert out_qr[1].data_ptr() == descale.data_ptr() and out_qr[1].shape == (7, 20, 2)
        assert out_qr[1].dtype == torch.uint8
    else:
        assert out_qr is None
    args, kwargs = prolog.call_args
    assert args[0].data_ptr() == fp8.data_ptr()
    assert args[1].data_ptr() == scale.data_ptr() and args[1].shape == (7, 80, 2)
    assert args[1].dtype == torch.float8_e8m0fnu
    assert args[12].data_ptr() == slots.data_ptr()
    assert kwargs == {"norm_eps": 1e-6}


def test_unfused_indexer_fails_before_swa_write():
    impl = SimpleNamespace(role=SimpleNamespace(is_index_source=True))
    attn = MagicMock()
    attn.indexer.fused_prologue_qw = None
    with (
        patch.object(fi3op, "load_flashinfer_mla_3op") as load,
        pytest.raises(RuntimeError, match="fused indexer"),
    ):
        fi3op.project_decode_qkv(impl, attn, torch.empty(1, 5120), None, None, SimpleNamespace())
    load.assert_not_called()
