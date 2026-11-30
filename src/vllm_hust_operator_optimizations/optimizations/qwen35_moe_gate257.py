from __future__ import annotations

import ast
import hashlib
import importlib
from pathlib import Path
from types import ModuleType

from ..api import Optimization, OptimizationResult

_MODEL = "vllm.model_executor.models.qwen3_next"
_MOE = "vllm_ascend.ops.fused_moe.fused_moe_0_23_0"
_HASHES = (
    "8d614ce262ab9340585f9a2ad4ab117228f076e3672fcb5f04930ff0a38223ae",
    "4137f6d71a3e92d70d4162227df233312a068ce1879f46ea0ba5941acfbe576b",
)


def _rewrite(model: str, moe: str) -> tuple[str, str]:
    model_text, moe_text = [model], [moe]

    def edit(target, old, new):
        if target[0].count(old) != 1:
            raise RuntimeError(f"expected one gate257 rewrite site: {old}")
        target[0] = target[0].replace(old, new)

    edit(model_text,"        if self.experts.is_internal_router:\n",'''        if (
            getattr(self.experts, "_trial_gate_owner", False)
            and not self.is_sequence_parallel
            and hidden_states.shape[0] in (1, 4)
            and hidden_states.dtype == torch.bfloat16
        ):
            final_hidden_states = self.experts(hidden_states=hidden_states, router_logits=hidden_states)
        elif self.experts.is_internal_router:
''')
    edit(moe_text,"        self._gate = kwargs.get(\"gate\")",'''        self._gate = kwargs.get("gate")
        shared = kwargs.get("shared_experts")
        scalar = getattr(shared, "expert_gate", None)
        self._trial_gate_owner = (
            self._gate is not None and scalar is not None
            and tuple(self._gate.weight.shape) == (256,2048)
            and tuple(scalar.weight.shape) == (1,2048)
            and self._gate.weight.dtype == scalar.weight.dtype == torch.bfloat16
            and not hasattr(self._gate, "weight_fp32")
            and not vllm_config.model_config.enforce_eager
            and vllm_config.compilation_config.cudagraph_mode.name in ("FULL", "FULL_AND_PIECEWISE")
            and not self.shared_multistream_overlap_gate
            and not vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self._trial_packed = None''')
    edit(moe_text,"def _shared_experts_part2(self, hidden_states: torch.Tensor, shared_gate_up: torch.Tensor):","def _shared_experts_part2(self, hidden_states: torch.Tensor, shared_gate_up: torch.Tensor, gate_out=None):")
    edit(moe_text,"            gate_out, _ = self._shared_experts.expert_gate(hidden_states)","            if gate_out is None:\n                gate_out, _ = self._shared_experts.expert_gate(hidden_states)")
    edit(moe_text,"def _forward_shared_experts(self, hidden_states: torch.Tensor, fused_moe_evts: FusedMoEEvents):","def _forward_shared_experts(self, hidden_states: torch.Tensor, fused_moe_evts: FusedMoEEvents, gate_out=None):")
    edit(moe_text,"self._shared_experts_part2(hidden_states, part1_out)","self._shared_experts_part2(hidden_states, part1_out, gate_out)")
    edit(moe_text,"        if self.shared_multistream_overlap_gate:\n            set_flash_common3_context",'''        gate_out = None
        if self._trial_gate_owner and router_logits.shape[-1] == 2048:
            assert router_logits.shape[-1] == 2048 and not self.is_internal_router
            M = hidden_states.shape[0]
            if M in (1, 4) and hidden_states.dtype == torch.bfloat16 and self._trial_packed is None:
                self._trial_packed = torch.cat((self._gate.weight.detach(), self._shared_experts.expert_gate.weight.detach()))
            if M in (1, 4) and hidden_states.dtype == torch.bfloat16:
                y = F.linear(hidden_states, self._trial_packed)
                router_logits, gate_out = y[:, :256].contiguous(), y[:, 256:]
            else:
                router_logits, _ = self._gate(hidden_states)
        if self.shared_multistream_overlap_gate:
            set_flash_common3_context''')
    edit(moe_text,"                    swiglu_limit=fused_moe_results.swiglu_limit,\n                ),","                    swiglu_limit=fused_moe_results.swiglu_limit,\n                ),\n                gate_out,")
    return model_text[0], moe_text[0]


def _prepare(module, original, updated, class_name):
    def methods(source):
        cls = next(
            node for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        return {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}

    before = methods(original)
    cls = getattr(module, class_name)
    replacements = []
    for name, node in methods(updated).items():
        if ast.dump(node) == ast.dump(before[name]):
            continue
        current = vars(cls)[name]
        if node.decorator_list or current.__module__ != module.__name__:
            raise RuntimeError(f"unsupported gate257 method: {class_name}.{name}")
        # Give zero-argument super() the original class, not a synthetic class.
        factory = ast.parse("def _make(__class__):\n    return None").body[0]
        factory.body = [node, ast.Return(value=ast.Name(id=name, ctx=ast.Load()))]
        namespace = {}
        tree = ast.fix_missing_locations(ast.Module(body=[factory], type_ignores=[]))
        code = compile(tree, module.__file__, "exec")
        exec(code, vars(module), namespace)  # noqa: S102 - hash-locked source only
        replacement = namespace["_make"](cls)
        replacement.__qualname__ = current.__qualname__
        replacements.append((cls, name, replacement))
    return replacements


class Qwen35MoEGate257(Optimization):
    optimization_id = "qwen35-moe-gate257"
    target_module = _MODEL

    def apply(self, module: ModuleType) -> OptimizationResult:
        if getattr(module, "_opset_gate257_applied", False):
            return OptimizationResult(self.optimization_id, "already-applied", "gate257 installed")
        moe = importlib.import_module(_MOE)
        modules = (module, moe)
        paths = [Path(m.__file__) for m in modules]
        sources = [p.read_bytes().replace(b"\r\n", b"\n") for p in paths]
        if tuple(hashlib.sha256(s).hexdigest() for s in sources) != _HASHES:
            raise RuntimeError("gate257 requires the exact experimental vLLM/Ascend sources")
        originals = [s.decode("utf-8") for s in sources]
        updated = _rewrite(*originals)
        changes = []
        for m, old, new, cls in zip(
            modules, originals, updated, ("Qwen3NextSparseMoeBlock", "AscendFusedMoE"), strict=True
        ):
            changes.extend(_prepare(m, old, new, cls))
        for cls, name, replacement in changes:
            setattr(cls, name, replacement)
        module._opset_gate257_applied = True
        return OptimizationResult(self.optimization_id, "applied", "experimental gate257 installed")
