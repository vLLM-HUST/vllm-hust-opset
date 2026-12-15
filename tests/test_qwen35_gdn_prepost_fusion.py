from types import ModuleType

import pytest

from vllm_hust_operator_optimizations.optimizations import (
    qwen35_gdn_prepost_fusion as gdn_opt,
)
from vllm_hust_operator_optimizations.registry import get_registry, register_builtins


def test_gdn_prepost_fusion_is_independently_selectable():
    register_builtins()
    selected = get_registry().select(("qwen35-gdn-prepost-fusion",))
    assert len(selected) == 1
    assert isinstance(selected[0], gdn_opt.Qwen35GDNPrePostFusion)
    assert selected[0].target_modules == (
        "vllm_ascend.ops.gdn",
        "vllm_ascend.patch.worker.patch_qwen3_5",
    )


def test_gdn_prepost_fusion_rejects_unexpected_module():
    opt = gdn_opt.Qwen35GDNPrePostFusion()
    fake = ModuleType("unrelated.module")
    with pytest.raises(RuntimeError, match="unexpected target module"):
        opt.apply(fake)


def test_gdn_prepost_fusion_fails_closed_on_unknown_gdn_structure():
    opt = gdn_opt.Qwen35GDNPrePostFusion()
    fake = ModuleType("vllm_ascend.ops.gdn")

    class AscendGatedDeltaNetAttention:
        def forward(self, hidden_states, output):
            return output

        def _forward_core(self, mixed_qkv, b, a, core_attn_out):
            return None

    fake.AscendGatedDeltaNetAttention = AscendGatedDeltaNetAttention
    with pytest.raises(RuntimeError, match="unsupported AscendGatedDeltaNetAttention"):
        opt.apply(fake)


def test_gdn_prepost_fusion_skips_310p_patch_module():
    opt = gdn_opt.Qwen35GDNPrePostFusion()
    fake_patch = ModuleType("vllm_ascend.patch.worker.patch_qwen3_5")
    fake_patch._GDN_PATCH_TARGET = object()
    fake_patch.AscendGatedDeltaNetAttention = object()
    fake_patch.is_310p = lambda: True

    result = opt.apply(fake_patch)
    assert result.state == "skipped"
    assert "310P" in result.detail
