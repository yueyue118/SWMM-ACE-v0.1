"""Engineering intent expressed relative to the frozen project, independent of DSL spelling."""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
import math
from typing import Any

from .controls import control_from_patch
from .costing import storage_volume_m3
from .patches import ALIASES, PARAM_SECTIONS, Patch, parse_patch

VOLUME_EPS = 1e-5
LEVEL_EPS = 1e-6


@dataclass(frozen=True)
class Intent:
    kind: str
    asset: str
    field: str
    value: Any
    rationale: str = ""

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.asset}.{self.field}"

    def expression(self) -> str:
        if self.kind == "pipe":
            args = {"to": self.value[0], "align": self.value[1]}
            action = "upgrade_conduit"
        elif self.kind == "storage":
            args = {"volume_m3": self.value}
            action = "add_storage"
        elif self.kind == "parameter":
            args = {self.field: self.value}
            action = "tune_parameter"
        else:
            args = {"rule": self.value}
            action = "set_control_rule"
        return str(Patch(action, (self.asset,), args, rationale=self.rationale))


def describe(compiler, specs, *, upsert=False) -> dict[str, Intent]:
    """A native add_storage is incremental. An adapter upsert sets the cumulative target."""
    state: dict[str, Intent] = {}
    controls: dict[str, str] = {}
    for spec in specs:
        p = parse_patch(spec)
        if p.action not in compiler.contract.allowed_actions:
            raise ValueError(f"动作 {p.action!r} 不在考场契约允许清单 {sorted(compiler.contract.allowed_actions)} 中")
        kw = dict(p.kwargs)

        def take(index, *aliases):
            values = ([p.args[index]] if len(p.args) > index else []) + [kw.pop(k) for k in aliases if k in kw]
            if len(values) != 1:
                raise ValueError(f"{p.action} 需要唯一的 {aliases[0]} 参数")
            return values[0]

        def finish(n):
            if len(p.args) > n or kw:
                raise ValueError(f"{p.action} 含未识别的参数 {list(kw)}")

        if p.action == "upgrade_conduit":
            asset = str(take(0, "conduit", "id"))
            dn, d = compiler.contract.resolve_diameter(take(1, "to"))
            if dn is None:
                raise ValueError(f"管段 {asset} 非商用标准规格")
            align = str(kw.pop("align", "invert")).lower().strip()
            finish(2)
            if align not in ("crown", "invert"):
                raise ValueError(f"{asset} 衔接方式应为 crown 或 invert")
            intent = Intent("pipe", asset, "diameter_align", (dn, align), p.rationale)
            prev = state.get(intent.key)
            if prev and not upsert and d < compiler.contract.resolve_diameter(prev.value[0])[1]:
                raise ValueError(f"管段 {asset} 禁止缩径")
        elif p.action == "add_storage":
            asset = str(take(0, "at", "node"))
            volume = float(take(1, "volume_m3"))
            finish(2)
            if not math.isfinite(volume) or volume <= 0:
                raise ValueError(f"add_storage({asset}) 新增容积必须 > 0 m³")
            intent = Intent("storage", asset, "added_m3", volume, p.rationale)
            prev = state.get(intent.key)
            if prev and not upsert:
                total = float(Decimal(str(volume)) + Decimal(str(prev.value)))
                intent = replace(intent, value=total, rationale=p.rationale or prev.rationale)
        elif p.action == "tune_parameter":
            target = str(take(0, "target"))
            if ":" not in target or not kw or len(p.args) > 1:
                raise ValueError("tune_parameter 需要 domain:object_id 和目标字段")
            domain, oid = target.split(":", 1)
            domain = domain.strip().lower()
            fields = set()
            for raw, value in kw.items():
                field = ALIASES.get(raw.lower(), raw.lower())
                if field in fields:
                    raise ValueError(f"同一补丁重复声明字段 {field}")
                fields.add(field)
                x = float(value)
                bounds = compiler.contract.parameter_bounds.get(domain, {}).get(field)
                if not bounds or compiler.contract.is_section_locked(PARAM_SECTIONS[domain]):
                    raise ValueError(f"{domain}.{field} 被锁定或未开放率定")
                if not math.isfinite(x) or not bounds[0] <= x <= bounds[1]:
                    raise ValueError(f"参数 {target}.{field}={x} 超出物理合理边界 {bounds}")
                intent = Intent("parameter", f"{domain}:{oid.strip()}", field, x, p.rationale)
                state[intent.key] = intent
            continue
        elif p.action == "set_control_rule":
            asset = str(take(0, "asset", "link"))
            if len(p.args) > 2 or kw.keys() - {"rule", "rule_name", "priority", "open_when",
                                              "open_at", "setting", "else_setting"}:
                raise ValueError(f"控制设施 {asset} 使用了未支持的参数")
            if compiler.contract.is_section_locked("CONTROLS"):
                raise ValueError("考场契约锁定了 [CONTROLS]，禁止执行 set_control_rule")
            name, rule = control_from_patch(compiler._base_inp, asset, p)
            if name.upper() in {n.upper() for n in compiler._base_inp["CONTROLS"]}:
                raise ValueError(f"不能覆盖母版控制规则 {name}")
            if name.upper() in controls and controls[name.upper()] != asset:
                raise ValueError(f"控制规则名 {name} 被不同设施共用")
            controls[name.upper()] = asset
            intent = Intent("control", asset, "rule", rule.to_inp_line().strip(), p.rationale)
        else:
            raise ValueError(f"未知动作 {p.action}")
        state[intent.key] = intent
    return state


def merge_states(base, heads):
    """Multi-way three-way merge. A missing key relative to the base represents deletion."""
    result = dict(base)
    conflicts = []
    changed = {name: set() for name in heads}
    for key in sorted(set(base).union(*heads.values())):
        before = base.get(key)
        edits = {}
        for name, state in heads.items():
            cur = state.get(key)
            if (cur.value if cur else None) != (before.value if before else None):
                edits[name] = cur
                changed[name].add(key)
        if not edits:
            continue
        values = {name: item.value if item else None for name, item in edits.items()}
        if len(set(values.values())) > 1:
            conflicts.append(issue("FIELD_CONFLICT", [key], before.value if before else None, values,
                                   "选择一致的目标，或先在同一分支明确修订该字段。"))
            continue
        item = next(iter(edits.values()))
        if item is None:
            result.pop(key, None)
        else:
            notes = sorted({v.rationale for v in edits.values() if v.rationale})
            result[key] = replace(item, rationale=" / ".join(notes))
    return result, changed, conflicts


def issue(code, path, expected, actual, suggestion):
    return dict(code=code, path=path, expected=expected, actual=actual, suggestion=suggestion)


def inspect_dependencies(inp, state):
    """Find joint constraints from physical connectivity and shared resources, not ID equality."""
    groups = {}
    rows = []
    for key, intent in sorted(state.items()):
        obj = intent.asset
        def use(resource):
            groups.setdefault(resource, []).append(key)
        if intent.kind == "pipe" and obj in inp["CONDUITS"]:
            co = inp["CONDUITS"][obj]
            for node in (co.from_node, co.to_node):
                use(f"node:{node}")
                for other, link in inp["CONDUITS"].items():
                    if other != obj and node in (link.from_node, link.to_node):
                        rows.append(dict(kind="adjacent", path=[key, f"node:{node}", f"pipe:{other}"]))
            use(f"pipe:{obj}")
        elif intent.kind == "storage":
            use(f"node:{obj}")
            if obj in inp["STORAGE"]:
                tank = inp["STORAGE"][obj]
                if tank.kind == "TABULAR":
                    use(f"curve:{tank.data}")
                    for sid, so in inp["STORAGE"].items():
                        if sid != obj and so.kind == "TABULAR" and so.data == tank.data:
                            rows.append(dict(kind="private_curve", path=[key, f"curve:{tank.data}", f"storage:{sid}"]))
        elif intent.kind == "control":
            use("rule:" + intent.value.splitlines()[0].split(None, 1)[1].upper())
        elif intent.kind == "parameter" and obj.startswith("conduit:"):
            use("pipe:" + obj.partition(":")[2])
    for res, paths in sorted(groups.items()):
        if len(paths) > 1:
            rows.append(dict(kind="joint", path=[paths[0], res, *paths[1:]]))
    return rows


def check_intents(compiler, inp, state):
    """Check quantities and both absolute pipe endpoints, also on the re-read serialized INP."""
    base = compiler._base_inp
    geom = compiler._snapshot_conduit_geometry(inp)
    rows = []

    def record(key, unit, expected, actual, tol=0.0):
        ok = (math.isfinite(actual) and abs(actual - expected) <= tol
              if isinstance(expected, (float, int)) else expected == actual)
        rows.append(dict(key=key, unit=unit, expected=expected, actual=actual, tolerance=tol, passed=ok))

    for key, intent in sorted(state.items()):
        name = intent.asset
        if intent.kind == "storage":
            prior = storage_volume_m3(base, name) if name in base["STORAGE"] else 0.0
            record(key, "m³", intent.value, storage_volume_m3(inp, name) - prior, VOLUME_EPS)
        elif intent.kind == "pipe":
            label, align = intent.value
            old, new = compiler._baseline_geometry[name], geom[name]
            record(key, "m", compiler.contract.resolve_diameter(label)[1], new["diameter_m"], LEVEL_EPS)
            for end in ("z1", "z2"):
                record(f"pipe:{name}.{align}.{end}", "m", old[end] + (old["diameter_m"] if align == "crown" else 0),
                       new[end] + (new["diameter_m"] if align == "crown" else 0), LEVEL_EPS)
        elif intent.kind == "parameter":
            domain, obj = name.split(":", 1)
            actual = getattr(inp[PARAM_SECTIONS[domain]][obj], intent.field)
            record(key, "", intent.value, float(actual), 1e-7)
        elif intent.kind == "control":
            rule = intent.value.splitlines()[0].split(None, 1)[1]
            record(key, "", intent.value, inp["CONTROLS"][rule].to_inp_line().strip())
    return rows
