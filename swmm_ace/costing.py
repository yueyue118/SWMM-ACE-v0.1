"""Final-state quantities and prices for the SI Astlingen benchmark."""
from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .contract import TaskContract


def _section(inp: Any, section: str) -> dict:
    return dict(inp[section]) if section in inp else {}


def _positive(value: Any, label: str, *, zero: bool = False) -> float:
    try:
        val = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} 缺值或非法") from exc
    if not math.isfinite(val) or val < 0 or (val == 0 and not zero):
        raise ValueError(f"{label} 无效 {val}")
    return val


def storage_volume_m3(inp: Any, storage_id: str) -> float:
    """Depth-integrated surface area. Match SWMM 5.2 table_getStorageVolume.

    Require an explicit depth-zero area for a tabular tank to remove ambiguity
    about the unmeasured bottom. Never sort malformed rows or assume zero cost.
    """
    tank = _section(inp, "STORAGE").get(storage_id)
    if tank is None:
        raise ValueError(f"调蓄池 {storage_id} 不存在")
    h = _positive(tank.depth_max, storage_id)
    kind = str(tank.kind).upper()
    if kind == "FUNCTIONAL":
        if not isinstance(tank.data, (list, tuple)) or len(tank.data) != 3:
            raise ValueError(f"{storage_id} FUNCTIONAL 参数不完整")
        a, b, c = (_positive(x, storage_id, zero=True) for x in tank.data)
        try:
            v = (a * h**(b+1) / (b+1) if a else 0.0) + c*h
        except OverflowError as exc:
            raise ValueError(f"{storage_id} 面积函数溢出") from exc
    elif kind == "TABULAR":
        curve = _section(inp, "CURVES").get(str(tank.data))
        if curve is None or str(curve.kind).upper() != "STORAGE":
            raise ValueError(f"{storage_id} 缺少有效 STORAGE 曲线 {tank.data}")
        pts = [(_positive(x, storage_id, zero=True), _positive(y, storage_id, zero=True))
               for x, y in curve.points]
        if len(pts) < 2 or pts[0][0] != 0 or any(x <= p for (p,_), (x,_) in zip(pts, pts[1:])):
            raise ValueError(f"{storage_id} 调蓄曲线须从 0 开始且水深严格递增")
        v = 0.0
        for (x0,y0), (x1,y1) in zip(pts, pts[1:]):
            dx = min(h, x1) - x0
            slope = (y1-y0) / (x1-x0)
            v += dx * (y0 + 0.5*dx*slope)
            if h <= x1:
                break
        else:
            dx = h - x1
            if slope < 0:
                dx = min(dx, -y1 / slope)
            v += dx * (y1 + 0.5*dx*slope)
    else:
        raise ValueError(f"暂不支持核价的调蓄类型 {storage_id} {kind}")
    return _positive(v, f"{storage_id} 容积")


def estimate_cost(contract: TaskContract, base_inp: Any, cand_inp: Any,
                  breakdown: list[dict[str, Any]] | None = None) -> float:
    """Charge each final pipe once, each positive storage delta, and changed controls."""
    cfg = contract.unit_costs_cny
    prices = {str(k).upper(): v for k,v in cfg.get("conduit_per_meter", {}).items()}
    items = []

    def charge(label: str, qty: float, unit: str, price: Any) -> None:
        rate = _positive(price, f"{label} 单价")
        amount = _positive(qty * rate, f"{label} 金额")
        items.append(dict(item=label, quantity=qty, unit=unit, unit_price_cny=rate, cost_cny=amount))

    pipes = _section(base_inp, "CONDUITS")
    changed = _section(cand_inp, "CONDUITS")
    old_x = _section(base_inp, "XSECTIONS")
    new_x = _section(cand_inp, "XSECTIONS")
    if pipes.keys() != changed.keys():
        raise ValueError("管段集合发生改变，无法核价")
    for cid, pipe in sorted(changed.items()):
        if cid not in old_x or cid not in new_x:
            raise ValueError(f"{cid} 缺少断面")
        old, new = old_x[cid], new_x[cid]
        diameter = _positive(new.height, cid)
        if (new.shape != old.shape or new.n_barrels != old.n_barrels or
                pipe.length != pipes[cid].length):
            raise ValueError(f"{cid} 形状、排数或长度被修改，无法套用扩径单价")
        if diameter == float(old.height):
            continue
        dn, nominal = contract.resolve_diameter(diameter)
        if not dn or diameter < float(old.height) or abs(nominal - diameter) > 1e-8:
            raise ValueError(f"{cid} 非法管径 {diameter}，无法核价")
        charge(f"conduit:{cid} ({dn})", _positive(pipe.length, cid), "m", prices.get(dn))

    tanks = _section(base_inp, "STORAGE")
    final = _section(cand_inp, "STORAGE")
    if tanks.keys() - final.keys():
        raise ValueError("原有调蓄池丢失，无法核价")
    for sid in sorted(final):
        prior = storage_volume_m3(base_inp, sid) if sid in tanks else 0.0
        delta = storage_volume_m3(cand_inp, sid) - prior
        if delta < -1e-7:
            raise ValueError(f"{sid} 调蓄容积缩减，无法按增容核价")
        if delta > 0:
            charge(f"storage:{sid} (+{delta:.1f} m³)", delta, "m³", cfg.get("storage_per_m3"))

    old_controls = _section(base_inp, "CONTROLS")
    new_controls = _section(cand_inp, "CONTROLS")
    for name in sorted(new_controls.keys() | old_controls.keys()):
        if str(new_controls.get(name)) != str(old_controls.get(name)):
            charge(f"control:{name}", 1, "rule", cfg.get("control_rule_per_asset"))
    total = round(_positive(math.fsum(i["cost_cny"] for i in items), "总价", zero=True), 2)
    if breakdown is not None:
        breakdown[:] = [{**i, "cost_cny": round(i["cost_cny"], 2)} for i in items]
    return total
