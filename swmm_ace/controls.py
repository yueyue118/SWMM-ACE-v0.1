"""Validate one control declaration without mutating the source network."""

from __future__ import annotations

import re
from typing import Any

from swmm_api.input_file.sections import Control

from .patches import Patch


def parse_rule(asset: str, rule_text: str, default_name: str) -> tuple[str, Control]:
    """Parse a SWMM rule, checking actuator identity and declared openings."""
    raw = rule_text.strip()
    if not re.search(r"\bIF\b", raw, re.I) or not re.search(r"\bTHEN\b", raw, re.I):
        raise ValueError(f"控制规则 {default_name} 缺少 IF / THEN 关键字")
    for match in re.finditer(r"\b(?:ORIFICE|WEIR|PUMP)\s+(\S+)\s+SETTING\s*=\s*([0-9.+-]+)", raw, re.I):
        target, value = match.group(1), float(match.group(2))
        if target != asset:
            raise ValueError(f"控制规则试图夹带修改其他未授权设施 {target!r}（仅允许 {asset!r}）")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"控制设施 {asset} 开度 SETTING={value} 越界，必须位于 [0.0, 1.0]")
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines[0].upper().startswith("RULE "):
        lines.insert(0, f"RULE {default_name}")
    name = lines[0].split(None, 1)[1].strip()
    rule = Control.create_section("\n".join(lines))[name]
    actions = list(rule.actions_if) + list(rule.actions_else)
    if not actions or any(action.label != asset for action in actions):
        raise ValueError(f"{asset} 控制规则夹带其他设施或无目标")
    return name, rule


def control_from_patch(base: Any, asset: str, patch: Patch) -> tuple[str, Control]:
    """Both the short form and a full rule block use the same grammar."""
    for section, kind in (("ORIFICES", "ORIFICE"), ("WEIRS", "WEIR"), ("PUMPS", "PUMP")):
        if section in base and asset in base[section]:
            break
    else:
        raise ValueError(f"set_control_rule 失败：可控设施 {asset!r} 不在 [ORIFICES]/[WEIRS]/[PUMPS] 中")

    kw = patch.kwargs
    name = str(kw.get("rule_name", f"ACE_{asset}"))
    priority = int(kw.get("priority", 10))
    raw = kw.get("rule")
    if raw is None and len(patch.args) > 1:
        raw = patch.args[1]
    if raw is not None:
        return parse_rule(asset, str(raw), name)

    setting = float(kw.get("setting", 1.0))
    other = kw.get("else_setting")
    if not 0.0 <= setting <= 1.0 or (other is not None and not 0.0 <= float(other) <= 1.0):
        raise ValueError(f"控制设施 {asset} SETTING 越界，必须位于 [0.0, 1.0]")
    if kw.get("open_when"):
        condition = str(kw["open_when"]).strip()
    else:
        start = kw.get("open_at")
        hours, rem = divmod(int(float(start)) if start is not None else 0, 3600)
        minutes, seconds = divmod(rem, 60)
        condition = f"SIMULATION TIME >= {hours:02d}:{minutes:02d}:{seconds:02d}"
    lines = [f"RULE {name}", f"IF {condition}", f"THEN {kind} {asset} SETTING = {setting:g}"]
    if other is not None:
        lines.append(f"ELSE {kind} {asset} SETTING = {float(other):g}")
    lines.append(f"PRIORITY {priority}")
    return parse_rule(asset, "\n".join(lines), name)
