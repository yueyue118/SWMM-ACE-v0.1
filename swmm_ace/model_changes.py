"""Compare physical fields, including changes implied by crown alignment, in SI units."""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Callable

from .costing import storage_volume_m3
from .patches import PARAM_SECTIONS


UNITS = {
    "height": "m", "length": "m", "elevation": "m", "depth_max": "m",
    "depth_init": "m", "depth_surcharge": "m", "area_ponded": "m²",
    "offset_upstream": "m", "offset_downstream": "m", "volume_m3": "m³",
    "area": "ha", "width": "m", "slope": "%", "imperviousness": "%",
    "storage_imperv": "mm", "storage_perv": "mm", "flow_max": "m³/s",
    "rate_max": "mm/h", "rate_min": "mm/h", "decay": "1/h",
    "roughness": "s/m^(1/3)", "n_imperv": "s/m^(1/3)", "n_perv": "s/m^(1/3)",
    "points": "m,m²",
}
PARAMETERS = {section: domain for domain, section in PARAM_SECTIONS.items()}
PHYSICAL = set(PARAMETERS) | {"STORAGE", "JUNCTIONS", "CURVES", "XSECTIONS"}


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else str(value)
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def compare_fields(contract: Any, base: Any, cand: Any, converted: set[str] | None,
                   reject: Callable[[str, str], None]) -> list[dict]:
    """Audit a final model regardless of which editor produced it."""
    changes = []

    def note(sec, oid, key, old, new, cause):
        changes.append(dict(section=sec, object=oid, field=key, before=_clean(old),
                            after=_clean(new), unit=UNITS.get(key, ""), cause=cause))

    def sections(inp):
        return {s: dict(inp[s]) if s in inp else {} for s in PHYSICAL}

    b, c = sections(base), sections(cand)
    can_store = "add_storage" in contract.allowed_actions
    can_grow = "upgrade_conduit" in contract.allowed_actions
    can_tune = "tune_parameter" in contract.allowed_actions
    bounds = contract.parameter_bounds
    old_nodes = {**b["JUNCTIONS"], **b["STORAGE"]}
    nodes = {**c["JUNCTIONS"], **c["STORAGE"]}
    changed_kind = c["STORAGE"].keys() - b["STORAGE"].keys()
    if (changed_kind != b["JUNCTIONS"].keys() - c["JUNCTIONS"].keys() or
            (changed_kind and not can_store) or (converted is not None and changed_kind != converted)):
        reject("C15", "检查井转调蓄池与授权对象不一致")
    valid_curves = {str(s.data) for s in c["STORAGE"].values() if str(s.kind).upper() == "TABULAR"}

    for sec in sorted(PHYSICAL):
        domain = PARAMETERS.get(sec)
        for oid in sorted(b[sec].keys() ^ c[sec].keys()):
            new_object = oid in c[sec]
            conversion = sec in ("STORAGE", "JUNCTIONS") and oid in changed_kind and can_store
            new_curve = sec == "CURVES" and new_object and oid in valid_curves and can_store
            note(sec, oid, "present", not new_object, new_object, "add_storage" if conversion or new_curve else "unauthorized")
            if not conversion and not new_curve:
                reject("C11" if can_tune and sec in PARAMETERS and sec != "CONDUITS" else "C15",
                       f"[{sec}] 非法新增或删除对象 {oid}")
        for oid in sorted(b[sec].keys() & c[sec].keys()):
            before, after = vars(b[sec][oid]), vars(c[sec][oid])
            for key in sorted(before.keys() | after.keys()):
                x, y = _clean(before.get(key)), _clean(after.get(key))
                if x == y:
                    continue
                cause = "unauthorized"
                code = "C15"
                if domain and can_tune and key in bounds.get(domain, {}) and not contract.is_section_locked(sec):
                    lo, hi = bounds[domain][key]
                    if isinstance(y, (float, int)) and math.isfinite(y) and lo <= y <= hi:
                        cause = "tune_parameter"
                    else:
                        code = "C11"
                elif sec == "XSECTIONS" and oid not in b["CONDUITS"]:
                    code = "N01"
                elif sec == "XSECTIONS" and can_grow and key == "height":
                    label, diameter = contract.resolve_diameter(y)
                    if label and y > x and abs(y-diameter) < 1e-8:
                        cause = "upgrade_conduit"
                elif sec == "CONDUITS" and can_grow and key in ("offset_upstream", "offset_downstream"):
                    cause = "crown"
                elif sec in ("JUNCTIONS", "STORAGE") and can_grow and key in ("depth_max", "elevation"):
                    cause = "crown"
                elif can_store and ((sec == "STORAGE" and key in ("kind", "data")) or
                                    (sec == "CURVES" and key == "points" and oid in valid_curves)):
                    cause = "add_storage"
                elif sec in ("JUNCTIONS", "STORAGE") and key in ("area_ponded", "depth_surcharge"):
                    code = "C03"
                elif sec in ("SUBCATCHMENTS", "SUBAREAS", "INFILTRATION") and can_tune:
                    code = "C11"
                note(sec, oid, key, x, y, cause)
                if cause == "unauthorized":
                    alias = {"area_ponded": "Aponded", "depth_surcharge": "SurDepth"}.get(key, key)
                    reject(code, f"[{sec}] {oid}.{alias} 未授权或越界 ({x} -> {y})")

    for nid in sorted(changed_kind & b["JUNCTIONS"].keys()):
        tank = c["STORAGE"][nid]
        if (tank.depth_init != b["JUNCTIONS"][nid].depth_init or tank.depth_surcharge != 0
                or tank.frac_evaporation != 0 or any(_clean(getattr(tank, key)) is not None
                    for key in ("suction_head", "hydraulic_conductivity", "moisture_deficit_init"))):
            reject("C03", f"调蓄转换 {nid} 不允许改变初始水深或附加 SurDepth、蒸发、渗漏")
    for sid in sorted(c["STORAGE"]):
        try:
            before = storage_volume_m3(base, sid) if sid in b["STORAGE"] else 0.0
            after = storage_volume_m3(cand, sid)
        except ValueError as exc:
            reject("C04", str(exc))
            continue
        if abs(after - before) > 1e-7:
            note("STORAGE", sid, "volume_m3", before, after, "derived")
            if after < before:
                reject("C15", f"调蓄池 {sid} 不允许缩减容积")
    # For each incoming pipe, its end invert is unchanged or drops by the
    # diameter increase. Neighbouring pipes must compensate the node drop.
    drops = {}
    for nid in sorted(nodes.keys() & old_nodes.keys()):
        old, new = old_nodes[nid], nodes[nid]
        drop = old.elevation - new.elevation
        drops[nid] = drop
        if drop < -1e-5 or abs(new.depth_max - old.depth_max - drop) > 1e-5:
            reject("C03", f"节点 {nid} 的 MaxDepth 和井底变化未保持地面标高")
    required_drop = defaultdict(float)
    for cid in sorted(b["CONDUITS"].keys() & c["CONDUITS"].keys()):
        if cid not in b["XSECTIONS"] or cid not in c["XSECTIONS"]:
            reject("C15", f"{cid} 缺少管道断面")
            continue
        old, new = b["CONDUITS"][cid], c["CONDUITS"][cid]
        delta = c["XSECTIONS"][cid].height - b["XSECTIONS"][cid].height
        u, v = old.from_node, old.to_node
        crown = old.offset_downstream + drops.get(v, 0.0) - new.offset_downstream
        if abs(crown) < 1e-5:
            crown = 0.0
        # Edited pipes must retain the chosen absolute elevation at BOTH ends.
        # Untreated outgoing pipes follow the node invert, retaining their old offset.
        expected_up = old.offset_upstream + (drops.get(u, 0.0) - crown if delta > 1e-6 else 0.0)
        retained = (abs(delta) <= 1e-6 and abs(new.offset_upstream - old.offset_upstream
                                                - drops.get(u, 0.0)) <= 1e-5)
        if (min(abs(crown), abs(crown - delta)) > 1e-5 or new.offset_downstream < 0
                or new.offset_upstream < 0 or (not retained and abs(new.offset_upstream - expected_up) > 1e-5)):
            reject("C15", f"{cid} ({u} → {v}) 偏置变化不符合扩径衔接")
            continue
        required_drop[u] = max(required_drop[u], crown - old.offset_upstream)
        required_drop[v] = max(required_drop[v], crown - old.offset_downstream)
    for nid, drop in drops.items():
        if abs(required_drop[nid] - drop) > 1e-5:
            reject("C15", f"{nid} 井底变化没有相应的管顶平接依据")
    return changes
