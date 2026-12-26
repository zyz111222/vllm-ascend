# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
import vllm.envs as vllm_envs
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.ascend_config import is_draft_config_context
from vllm_ascend.patch.worker import patch_dspark


@pytest.mark.parametrize("architecture", ["GlmMoeDsaForCausalLM", "KimiK31ForConditionalGeneration"])
# inherits_quant follows from the draft architecture and whether it shares the
# target checkpoint, so it travels with them rather than crossing them.
@pytest.mark.parametrize(
    ("draft_architecture", "same_checkpoint", "inherits_quant"),
    [
        ("Glm5DSparkForCausalLM", True, True),
        ("Qwen3DSparkModel", False, False),
        ("MistralLarge4DSparkModel", True, False),
    ],
)
@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("fail", [True, False])
def test_dspark_draft_partition_isolation(
    monkeypatch, architecture, draft_architecture, same_checkpoint, inherits_quant, pp_size, fail
):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        model_config=SimpleNamespace(model="target", architecture=architecture),
        speculative_config=SimpleNamespace(
            method="dspark",
            draft_model_config=SimpleNamespace(
                model="target" if same_checkpoint else "draft",
                architectures=[draft_architecture],
            ),
        ),
        quant_config=object(),
    )
    get_pp_group = lambda: SimpleNamespace(world_size=pp_size)
    monkeypatch.setattr(patch_dspark.dspark_utils, "get_pp_group", get_pp_group, raising=False)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "42,36")
    should_share = eagle_utils._should_share
    get_quant_config = patch_dspark.model_utils.get_draft_quant_config
    assert "_should_share" not in vars(patch_dspark.dspark_utils)

    def load(target, received_config):
        assert received_config is config
        assert is_draft_config_context()
        assert config.parallel_config.pipeline_parallel_size == pp_size
        expected_partition = None if pp_size > 1 else "42,36"
        assert expected_partition == vllm_envs.VLLM_PP_LAYER_PARTITION
        assert patch_dspark.dspark_utils.get_pp_group().world_size == pp_size
        # Native PP loading and sharing are not overridden.
        from vllm.v1.worker.gpu.spec_decode.eagle.utils import _should_share

        assert _should_share is should_share
        assert "_should_share" not in vars(patch_dspark.dspark_utils)
        if inherits_quant:
            assert patch_dspark.model_utils.get_draft_quant_config(config) is config.quant_config
        else:
            assert patch_dspark.model_utils.get_draft_quant_config is get_quant_config
        if fail:
            raise RuntimeError("draft load failed")
        return target

    monkeypatch.setattr(patch_dspark, "_original_load_dspark_model", load)
    target = object()
    if fail:
        with pytest.raises(RuntimeError, match="draft load failed"):
            patch_dspark._load_dspark_model_with_target_quant(target, config)
    else:
        assert patch_dspark._load_dspark_model_with_target_quant(target, config) is target
    assert config.parallel_config.pipeline_parallel_size == pp_size
    assert not is_draft_config_context()
    assert vllm_envs.VLLM_PP_LAYER_PARTITION == "42,36"
    assert eagle_utils._should_share is should_share
    assert patch_dspark.model_utils.get_draft_quant_config is get_quant_config
    assert patch_dspark.dspark_utils.get_pp_group is get_pp_group
    assert "_should_share" not in vars(patch_dspark.dspark_utils)


@pytest.mark.parametrize("is_28_core", [True, False])
@pytest.mark.parametrize("fail", [True, False])
def test_v41_sharing_override_scoped_to_28_core_draft_load(monkeypatch, is_28_core, fail):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        model_config=SimpleNamespace(model="target"),
        speculative_config=SimpleNamespace(
            method="dspark",
            draft_model_config=SimpleNamespace(model="target", architectures=["DeepseekV41DSparkModel"]),
        ),
        quant_config=None,
    )
    original = eagle_utils._should_share
    monkeypatch.setattr(patch_dspark, "is_28_cube_core_device", lambda: is_28_core)

    def load(target, config):
        assert eagle_utils._should_share is (patch_dspark._should_share_v41_weight if is_28_core else original)
        if fail:
            raise RuntimeError("draft load failed")
        return target

    monkeypatch.setattr(patch_dspark, "_original_load_dspark_model", load)
    if fail:
        with pytest.raises(RuntimeError, match="draft load failed"):
            patch_dspark._load_dspark_model_with_target_quant(None, config)
    else:
        patch_dspark._load_dspark_model_with_target_quant(None, config)
    assert eagle_utils._should_share is original


@pytest.mark.parametrize("flag", ["has_own_embed_tokens", "has_own_lm_head"])
@pytest.mark.parametrize("different_row", [None, 0, 1024, 2048])
def test_v41_share_weight_exact_chunks(monkeypatch, flag, different_row):
    draft_model = SimpleNamespace(**{flag: True})
    draft = SimpleNamespace(weight=torch.ones(2049, 2, dtype=torch.bfloat16))
    target = SimpleNamespace(weight=draft.weight.clone())
    if different_row is not None:
        target.weight[different_row, -1] = 0
    equal = torch.equal
    rows = []

    def check(a, b):
        rows.append(a.shape[0])
        return equal(a, b)

    monkeypatch.setattr(torch, "equal", check)
    assert patch_dspark._should_share_v41_weight(draft_model, flag, draft, target) is (different_row is None)
    assert rows == [1024, 1024, 1][: 3 if different_row is None else different_row // 1024 + 1]


def test_v41_share_weight_preserves_eagle_rules():
    share = patch_dspark._should_share_v41_weight
    flag = "has_own_lm_head"
    model = SimpleNamespace(has_own_lm_head=True)
    weight = SimpleNamespace(weight=torch.ones(2, 2))
    assert not share(model, flag, weight, SimpleNamespace(weight=torch.ones(3, 2)))
    assert not share(model, flag, None, weight)
    assert not share(model, flag, SimpleNamespace(qweight=weight.weight), weight)
    packed = SimpleNamespace(weight=weight.weight.byte())
    assert not share(model, flag, packed, packed)
    assert share(SimpleNamespace(), flag, None, weight)
