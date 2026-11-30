from types import ModuleType

import pytest

from vllm_hust_operator_optimizations.optimizations import qwen35_moe_gate257 as gate
from vllm_hust_operator_optimizations.registry import get_registry, register_builtins


def test_gate257_is_independently_selectable():
    register_builtins()
    assert get_registry().select(()) == ()
    assert isinstance(get_registry().select(("qwen35-moe-gate257",))[0], gate.Qwen35MoEGate257)


def test_missing_rewrite_anchor_fails_closed():
    with pytest.raises(RuntimeError, match="expected one"):
        gate._rewrite("", "")


def test_method_replacement_preserves_zero_argument_super():
    module = ModuleType("gate_fixture")
    module.__file__ = "gate_fixture.py"
    original = (
        "class Parent:\n    def value(self):\n        return 1\n"
        "class Child(Parent):\n    def value(self):\n        return super().value()\n"
    )
    exec(original, vars(module))  # noqa: S102 - static test fixture
    changes = gate._prepare(
        module, original, original.replace("super().value()", "super().value() + 2"), "Child"
    )
    assert module.Child().value() == 1
    for cls, name, replacement in changes:
        setattr(cls, name, replacement)
    assert module.Child().value() == 3
