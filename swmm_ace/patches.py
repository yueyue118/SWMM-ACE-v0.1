"""Engineering action syntax. Parsing does not depend on a loaded network."""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any


PARAM_SECTIONS = {"subcatchment": "SUBCATCHMENTS", "subarea": "SUBAREAS",
                  "infiltration": "INFILTRATION", "conduit": "CONDUITS"}
ALIASES = {"imperv": "imperviousness", "n": "roughness", "s_imperv": "storage_imperv",
           "s_perv": "storage_perv", "max_rate": "rate_max", "min_rate": "rate_min"}


@dataclass
class Patch:
    """结构化工程补丁动作对象."""

    action: str
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    raw_expr: str = ""
    rationale: str = ""

    def __str__(self) -> str:
        if self.raw_expr:
            return self.raw_expr
        parts = [repr(a) for a in self.args] + [f"{k}={v!r}" for k, v in self.kwargs.items()]
        if self.rationale and "rationale" not in self.kwargs:
            parts.append(f"rationale={self.rationale!r}")
        return f"{self.action}({', '.join(parts)})"


def parse_patch(spec: str | Patch | dict[str, Any]) -> Patch:
    """安全解析补丁 DSL 字符串（如 \"upgrade_conduit('C22', to='DN1200', align='crown')\"）或字典为 Patch 对象."""
    if isinstance(spec, Patch):
        return spec
    if isinstance(spec, dict):
        action = str(spec["action"])
        args = tuple(spec.get("args", ()))
        kwargs = dict(spec.get("kwargs", {}))
        rationale = str(spec.get("rationale", kwargs.pop("rationale", "")))
        return Patch(action=action, args=args, kwargs=kwargs, rationale=rationale)

    expr = str(spec).strip()
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"补丁语法解析失败: {expr!r} ({exc})") from exc

    call = tree.body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
        raise ValueError(f"补丁必须是函数调用格式 action(...): {expr!r}")

    action = call.func.id
    args = tuple(ast.literal_eval(a) for a in call.args)
    kwargs: dict[str, Any] = {}
    for kw in call.keywords:
        if kw.arg is None:
            raise ValueError(f"补丁不支持 **kwargs 展开: {expr!r}")
        if kw.arg in kwargs:
            raise ValueError(f"补丁参数 {kw.arg} 重复")
        kwargs[kw.arg] = ast.literal_eval(kw.value)

    rationale = str(kwargs.pop("rationale", "") or "")
    return Patch(action=action, args=args, kwargs=kwargs, raw_expr=expr, rationale=rationale)
