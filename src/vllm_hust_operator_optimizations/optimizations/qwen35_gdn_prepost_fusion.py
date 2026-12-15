from __future__ import annotations

import inspect
import sys
from types import ModuleType

from ..api import Optimization, OptimizationResult

_GDN_MODULE = "vllm_ascend.ops.gdn"
_PATCH_MODULE = "vllm_ascend.patch.worker.patch_qwen3_5"
_BASE_GDN_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_CUSTOM_OP_NAME = "hust_gdn_gated_rmsnorm"


def _num_vectorcores() -> int:
    from .qwen35_gdn_prepost_kernel import num_vectorcores

    return num_vectorcores()


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _get_kernels():
    from .qwen35_gdn_prepost_kernel import (
        fused_gdn_gated_rmsnorm,
        fused_gdn_post_conv_prep,
    )

    return fused_gdn_post_conv_prep, fused_gdn_gated_rmsnorm


def _can_use_fused_post_conv(
    mixed_qkv,
    b,
    a,
    A_log,
    dt_bias,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> bool:
    import torch

    if mixed_qkv is None or b is None or a is None:
        return False
    if mixed_qkv.ndim != 2 or b.ndim != 2 or a.ndim != 2:
        return False
    if mixed_qkv.dtype not in (torch.bfloat16, torch.float16):
        return False
    if b.dtype != mixed_qkv.dtype or a.dtype != mixed_qkv.dtype:
        return False
    if mixed_qkv.stride(-1) != 1 or b.stride(-1) != 1 or a.stride(-1) != 1:
        return False
    if A_log.stride(-1) != 1 or dt_bias.stride(-1) != 1:
        return False
    if not (
        _is_power_of_two(num_k_heads)
        and _is_power_of_two(num_v_heads)
        and _is_power_of_two(head_k_dim)
        and _is_power_of_two(head_v_dim)
    ):
        return False
    if num_k_heads * head_k_dim * 2 + num_v_heads * head_v_dim != mixed_qkv.shape[-1]:
        return False
    if b.shape[-1] != num_v_heads or a.shape[-1] != num_v_heads:
        return False
    # Keep per-token tile comfortably inside Ascend 910B2 192KB Unified Buffer.
    return num_k_heads * head_k_dim <= 2048 and num_v_heads * head_v_dim <= 4096


def _can_use_fused_norm(norm_mod, core_attn_out, z) -> bool:
    import torch

    if norm_mod is None or core_attn_out.ndim != 3 or z.ndim != 3:
        return False
    if core_attn_out.shape != z.shape:
        return False
    if core_attn_out.dtype not in (torch.bfloat16, torch.float16):
        return False
    if z.dtype != core_attn_out.dtype:
        return False
    if not core_attn_out.is_contiguous():
        return False
    if z.stride(-1) != 1 or z.stride(-2) != z.shape[-1]:
        return False
    if getattr(norm_mod, "group_size", None) is not None:
        return False
    if not getattr(norm_mod, "norm_before_gate", False):
        return False
    if getattr(norm_mod, "bias", None) is not None:
        return False
    activation = getattr(norm_mod, "activation", "swish")
    if activation not in ("silu", "swish"):
        return False
    _, h_v, d_v = core_attn_out.shape
    if not (_is_power_of_two(h_v) and _is_power_of_two(d_v)):
        return False
    return h_v * d_v <= 4096


def _ensure_custom_op_registered() -> None:
    import torch
    from vllm.utils.torch_utils import direct_register_custom_op

    if hasattr(torch.ops.vllm, _CUSTOM_OP_NAME):
        return

    def hust_gdn_gated_rmsnorm(
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        _, fused_norm = _get_kernels()
        return fused_norm(x, z, weight, eps)

    def hust_gdn_gated_rmsnorm_fake(
        x: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        return torch.empty(
            (x.shape[0], x.shape[1] * x.shape[2]), dtype=x.dtype, device=x.device
        )

    concrete = {
        "x": torch.Tensor,
        "z": torch.Tensor,
        "weight": torch.Tensor,
        "eps": float,
        "return": torch.Tensor,
    }
    hust_gdn_gated_rmsnorm.__annotations__ = concrete
    hust_gdn_gated_rmsnorm_fake.__annotations__ = concrete

    direct_register_custom_op(
        op_name=_CUSTOM_OP_NAME,
        op_func=hust_gdn_gated_rmsnorm,
        fake_impl=hust_gdn_gated_rmsnorm_fake,
        mutates_args=[],
        dispatch_key="PrivateUse1",
    )


def _validate_gdn_class(cls: type) -> None:
    for method_name in ("forward", "_forward_core"):
        fn = getattr(cls, method_name, None)
        if fn is None:
            raise RuntimeError(
                f"AscendGatedDeltaNetAttention missing required method: {method_name}"
            )
    fwd_src = inspect.getsource(cls.forward)
    core_src = inspect.getsource(cls._forward_core)
    if "torch.ops.vllm.qwen_gdn_attention_core" not in fwd_src:
        raise RuntimeError("unsupported AscendGatedDeltaNetAttention.forward structure")
    if (
        "npu_causal_conv1d_custom" not in core_src
        or "DeviceOperator.fused_gdn_gating" not in core_src
        or "npu_recurrent_gated_delta_rule" not in core_src
        or "chunk_gated_delta_rule" not in core_src
    ):
        raise RuntimeError(
            "unsupported AscendGatedDeltaNetAttention._forward_core structure"
        )


def _make_patched_methods(gdn_module: ModuleType, orig_forward, orig_forward_core):
    def fused_forward(self, hidden_states, output):
        import torch

        if hasattr(self, "in_proj_qkv") or self.gqa_interleaved_layout:
            return orig_forward(self, hidden_states, output)

        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
        num_tokens = mixed_qkvz.size(0)
        qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
        z_size = self.value_dim // self.tp_size
        mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        ba, _ = self.in_proj_ba(hidden_states)
        b, a = self._split_ba_for_tp(ba)

        core_attn_out = torch.zeros(
            (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            self.prefix,
            False,
        )

        gdn_module.maybe_save_kv_layer_to_connector("", [])
        if _can_use_fused_norm(self.norm, core_attn_out, z):
            normed = getattr(torch.ops.vllm, _CUSTOM_OP_NAME)(
                core_attn_out,
                z,
                self.norm.weight,
                float(self.norm.eps),
            )
            output[:num_tokens], _ = self.out_proj(normed)
        else:
            z_shape_og = z.shape
            c2 = core_attn_out.reshape(-1, core_attn_out.shape[-1])
            z2 = z.reshape(-1, z.shape[-1])
            c2 = self.norm(c2, z2)
            c2 = c2.reshape(z_shape_og)
            c2 = gdn_module.rearrange(c2, "... h d -> ... (h d)")
            output[:num_tokens], _ = self.out_proj(c2)

    def fused_forward_core(self, mixed_qkv, b, a, core_attn_out):
        import torch

        forward_context = gdn_module.get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            return

        attn_meta = attn_metadata[self.prefix]
        if (
            attn_meta.spec_sequence_masks is not None
            or gdn_module.get_pcp_group().world_size > 1
        ):
            return orig_forward_core(
                self, mixed_qkv, b.contiguous(), a.contiguous(), core_attn_out
            )

        num_k_heads = self.num_k_heads // self.tp_size
        num_v_heads = self.num_v_heads // self.tp_size
        num_actual_tokens = attn_meta.num_actual_tokens
        mixed_qkv_act = mixed_qkv[:num_actual_tokens]
        b_act = b[:num_actual_tokens]
        a_act = a[:num_actual_tokens]

        if not _can_use_fused_post_conv(
            mixed_qkv_act,
            b_act,
            a_act,
            self.A_log,
            self.dt_bias,
            num_k_heads,
            num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
        ):
            return orig_forward_core(
                self, mixed_qkv, b.contiguous(), a.contiguous(), core_attn_out
            )

        self_kv_cache = self.kv_cache
        ssm_state = self_kv_cache[1]
        non_spec_state_indices_tensor = attn_meta.non_spec_state_indices_tensor
        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        conv_weights_T = conv_weights.transpose(0, 1)
        activation_num = 1 if self.activation else 0

        if attn_meta.num_prefills > 0:
            conv_meta = attn_meta.non_spec_prefill_metadata.causal_conv1d
            conv_out = torch.empty_like(mixed_qkv_act)
            torch.ops._C_ascend.npu_causal_conv1d_custom(
                conv_out,
                mixed_qkv_act,
                conv_weights_T,
                conv_state=self_kv_cache[0],
                bias_opt=self.conv1d.bias,
                query_start_loc_opt=conv_meta.query_start_loc,
                cache_indices_opt=conv_meta.cache_indices,
                initial_state_mode_opt=conv_meta.initial_state_mode,
                num_accepted_tokens_opt=None,
                activation_mode=activation_num,
                pad_slot_id=gdn_module.PAD_SLOT_ID,
                run_mode=0,
            )
            mixed_qkv_non_spec = conv_out
        elif attn_meta.num_decodes > 0:
            conv_meta = attn_meta.non_spec_decode_metadata.causal_conv1d
            conv_out = torch.empty_like(mixed_qkv_act)
            torch.ops._C_ascend.npu_causal_conv1d_custom(
                conv_out,
                mixed_qkv_act,
                conv_weights_T,
                conv_state=self_kv_cache[0],
                bias_opt=self.conv1d.bias,
                query_start_loc_opt=conv_meta.query_start_loc,
                cache_indices_opt=conv_meta.cache_indices,
                initial_state_mode_opt=None,
                num_accepted_tokens_opt=None,
                activation_mode=activation_num,
                pad_slot_id=gdn_module.PAD_SLOT_ID,
                run_mode=1,
            )
            mixed_qkv_non_spec = conv_out
        else:
            return

        fused_post_conv, _ = _get_kernels()
        (
            query_non_spec,
            key_non_spec,
            value_non_spec,
            g_non_spec,
            beta_non_spec,
        ) = fused_post_conv(
            mixed_qkv_non_spec,
            b_act,
            a_act,
            self.A_log,
            self.dt_bias,
            num_k_heads,
            num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
        )

        split_non_spec = attn_meta.num_prefills > 0 and attn_meta.num_decodes > 0
        num_decode_tokens = attn_meta.num_decode_tokens

        if split_non_spec:
            actual_seq_lengths = attn_meta.non_spec_decode_metadata.actual_seq_lengths
            core_attn_out_decode = torch.ops._C_ascend.npu_recurrent_gated_delta_rule(
                query=query_non_spec[:, :num_decode_tokens].squeeze(0),
                key=key_non_spec[:, :num_decode_tokens].squeeze(0),
                value=value_non_spec[:, :num_decode_tokens].squeeze(0),
                g=g_non_spec[:, :num_decode_tokens].squeeze(0),
                beta=beta_non_spec[:, :num_decode_tokens].squeeze(0),
                state=ssm_state,
                scale=self.head_k_dim**-0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=non_spec_state_indices_tensor[: attn_meta.num_decodes],
            ).unsqueeze(0)
        else:
            core_attn_out_decode = None

        if attn_meta.num_prefills > 0:
            prefill_query_start_loc = attn_meta.prefill_query_start_loc
            prefill_state_indices = attn_meta.prefill_state_indices
            prefill_has_initial_state = attn_meta.prefill_has_initial_state
            if split_non_spec:
                query_p = query_non_spec[:, num_decode_tokens:]
                key_p = key_non_spec[:, num_decode_tokens:]
                value_p = value_non_spec[:, num_decode_tokens:]
                g_p = g_non_spec[:, num_decode_tokens:]
                beta_p = beta_non_spec[:, num_decode_tokens:]
            else:
                query_p = query_non_spec
                key_p = key_non_spec
                value_p = value_non_spec
                g_p = g_non_spec
                beta_p = beta_non_spec

            initial_state = (
                ssm_state[prefill_state_indices].transpose(-1, -2).contiguous()
            )
            gdn_module.clear_ssm_states(initial_state, prefill_has_initial_state)
            core_attn_out_non_spec, last_recurrent_state = (
                gdn_module.chunk_gated_delta_rule(
                    q=query_p,
                    k=key_p,
                    v=value_p,
                    g=g_p,
                    beta=beta_p,
                    initial_state=initial_state,
                    output_final_state=True,
                    cu_seqlens=prefill_query_start_loc,
                    prebuilt_meta=attn_meta.non_spec_prefill_metadata.chunk,
                    head_first=False,
                    use_qk_l2norm_in_kernel=False,
                )
            )
            ssm_state[prefill_state_indices] = (
                last_recurrent_state.transpose(-1, -2).contiguous().to(ssm_state.dtype)
            )
            if split_non_spec:
                core_attn_out_non_spec = torch.cat(
                    [core_attn_out_decode, core_attn_out_non_spec], dim=1
                )
        elif attn_meta.num_decodes > 0:
            actual_seq_lengths = attn_meta.non_spec_decode_metadata.actual_seq_lengths
            core_attn_out_non_spec = torch.ops._C_ascend.npu_recurrent_gated_delta_rule(
                query=query_non_spec.squeeze(0),
                key=key_non_spec.squeeze(0),
                value=value_non_spec.squeeze(0),
                g=g_non_spec.squeeze(0),
                beta=beta_non_spec.squeeze(0),
                state=ssm_state,
                scale=self.head_k_dim**-0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=non_spec_state_indices_tensor,
            ).unsqueeze(0)
        else:
            return

        core_attn_out[:num_actual_tokens] = core_attn_out_non_spec.squeeze(0)

    fused_forward.__name__ = orig_forward.__name__
    fused_forward.__wrapped__ = orig_forward
    fused_forward_core.__name__ = orig_forward_core.__name__
    fused_forward_core.__wrapped__ = orig_forward_core
    return fused_forward, fused_forward_core


class Qwen35GDNPrePostFusion(Optimization):
    """Fuse Gated DeltaNet post-conv QKV split/L2Norm/gating and strided gated RMSNorm."""

    optimization_id = "qwen35-gdn-prepost-fusion"
    target_module = _GDN_MODULE

    @property
    def target_modules(self) -> tuple[str, ...]:
        return (_GDN_MODULE, _PATCH_MODULE)

    def _apply_gdn_module(self, module: ModuleType) -> OptimizationResult:
        cls = getattr(module, "AscendGatedDeltaNetAttention", None)
        if cls is None:
            raise RuntimeError("missing AscendGatedDeltaNetAttention in vllm_ascend.ops.gdn")
        if getattr(cls, "_vllm_hust_gdn_prepost_applied", False):
            return OptimizationResult(
                self.optimization_id,
                "already-applied",
                "GDN pre/post fusion already installed on AscendGatedDeltaNetAttention",
            )
        _validate_gdn_class(cls)
        _ensure_custom_op_registered()

        orig_forward = cls.forward
        orig_forward_core = cls._forward_core
        fused_forward, fused_forward_core = _make_patched_methods(
            module, orig_forward, orig_forward_core
        )
        cls.forward = fused_forward
        cls._forward_core = fused_forward_core
        cls._vllm_hust_gdn_prepost_orig_forward = orig_forward
        cls._vllm_hust_gdn_prepost_orig_forward_core = orig_forward_core
        cls._vllm_hust_gdn_prepost_applied = True

        # Propagate if patch_qwen3_5 already bound the old methods onto QwenGatedDeltaNetAttention.
        base_mod = sys.modules.get(_BASE_GDN_MODULE)
        if base_mod is not None:
            base_cls = getattr(base_mod, "QwenGatedDeltaNetAttention", None)
            if base_cls is not None and getattr(base_cls, "forward", None) is orig_forward:
                base_cls.forward = fused_forward
            if (
                base_cls is not None
                and getattr(base_cls, "_forward_core", None) is orig_forward_core
            ):
                base_cls._forward_core = fused_forward_core

        return OptimizationResult(
            self.optimization_id,
            "applied",
            "installed GDN post-conv and strided gated RMSNorm fusion",
        )

    def _apply_patch_module(self, module: ModuleType) -> OptimizationResult:
        target = getattr(module, "_GDN_PATCH_TARGET", None)
        ascend_cls = getattr(module, "AscendGatedDeltaNetAttention", None)
        if target is None or ascend_cls is None:
            raise RuntimeError(
                "unsupported vllm_ascend.patch.worker.patch_qwen3_5 structure"
            )
        is_310p_fn = getattr(module, "is_310p", None)
        if callable(is_310p_fn) and is_310p_fn():
            return OptimizationResult(
                self.optimization_id,
                "skipped",
                "310P path left unmodified (fail-closed)",
            )
        if not getattr(ascend_cls, "_vllm_hust_gdn_prepost_applied", False):
            gdn_mod = sys.modules.get(_GDN_MODULE)
            if gdn_mod is not None:
                self._apply_gdn_module(gdn_mod)
        if getattr(ascend_cls, "_vllm_hust_gdn_prepost_applied", False):
            target.forward = ascend_cls.forward
            target._forward_core = ascend_cls._forward_core
            return OptimizationResult(
                self.optimization_id,
                "applied",
                "bound GDN pre/post fusion onto QwenGatedDeltaNetAttention",
            )
        return OptimizationResult(
            self.optimization_id,
            "skipped",
            "AscendGatedDeltaNetAttention not patched yet",
        )

    def apply(self, module: ModuleType) -> OptimizationResult:
        if module.__name__ == _GDN_MODULE:
            return self._apply_gdn_module(module)
        if module.__name__ == _PATCH_MODULE:
            return self._apply_patch_module(module)
        raise RuntimeError(f"unexpected target module: {module.__name__}")
