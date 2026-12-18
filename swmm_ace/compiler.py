"""部件 1B：工程补丁语言编译器、GB 50014 规范检查与上下游连锁影响分析 (compiler.py)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any

from swmm_api import read_inp_file
from swmm_api.input_file.sections import Curve, Storage

from .contract import TaskContract
from .controls import parse_rule
from .intents import Intent, VOLUME_EPS, check_intents, describe, issue
from .costing import estimate_cost, storage_volume_m3 as _compute_storage_volume_m3
from .patches import PARAM_SECTIONS, Patch, parse_patch


@dataclass
class CompileReport:
    """第 1 级毫秒级编译反馈结果（只报告连锁影响与违规条文，不擅自替 AI 修改）."""

    passed: bool
    patches: list[Patch] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    side_effects: list[dict[str, Any]] = field(default_factory=list)
    estimated_cost_cny: float = 0.0
    cost_breakdown: list[dict[str, Any]] = field(default_factory=list)
    converted_storage_junctions: set[str] = field(default_factory=set)
    intent_checks: list[dict[str, Any]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    compile_ms: float = 0.0
    compiled_inp: Any = field(default=None, repr=False)

    @property
    def needs_rationale(self) -> bool:
        return bool(self.warnings) and not any(p.rationale.strip() for p in self.patches)

    def write_inp(self, dest_path: str | Path) -> Path:
        """导出尽量保留原始注释与坐标的标准 EPA SWMM .inp 文件."""
        if self.compiled_inp is None:
            raise RuntimeError("编译未产生有效模型对象，无法导出 .inp")
        out = Path(dest_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.compiled_inp.write_file(str(out))
        return out


def _sec(inp_obj: Any, name: str) -> Any:
    return inp_obj[name] if name in inp_obj else None


def _node_info(inp_obj: Any, node_id: str) -> tuple[str, Any]:
    for sec_name in ("JUNCTIONS", "STORAGE", "OUTFALLS"):
        sec = _sec(inp_obj, sec_name)
        if sec is not None and node_id in sec:
            return sec_name, sec[node_id]
    raise KeyError(f"节点 {node_id!r} 不存在")


def _manning_full_velocity_mps(diameter_m: float, slope: float, roughness: float) -> float:
    if diameter_m <= 0 or slope <= 0 or roughness <= 0:
        return 0.0
    rh = diameter_m / 4.0
    return (1.0 / roughness) * (rh ** (2.0 / 3.0)) * math.sqrt(slope)


class PatchCompiler:
    """毫秒级第 1 级工程补丁编译器（契约校验 + 补丁应用 + 连锁影响分析 + GB 50014 核查）."""

    def __init__(self, contract: TaskContract) -> None:
        self.contract = contract
        self._base_inp = read_inp_file(str(contract.base_inp_path))
        # 预触发关键可变段惰性解析，使后续 deepcopy 快速且完整
        for sec_name in (
            "OPTIONS",
            "SUBCATCHMENTS",
            "SUBAREAS",
            "INFILTRATION",
            "JUNCTIONS",
            "OUTFALLS",
            "STORAGE",
            "CONDUITS",
            "ORIFICES",
            "XSECTIONS",
            "CONTROLS",
            "CURVES",
            "COORDINATES",
        ):
            _ = _sec(self._base_inp, sec_name)

        self._baseline_geometry = self._snapshot_conduit_geometry(self._base_inp)

    @staticmethod
    def _snapshot_conduit_geometry(inp_obj: Any) -> dict[str, dict[str, float]]:
        cond_sec = _sec(inp_obj, "CONDUITS") or {}
        xs_sec = _sec(inp_obj, "XSECTIONS") or {}
        out: dict[str, dict[str, float]] = {}
        for cid, co in cond_sec.items():
            d = float(xs_sec[cid].height) if cid in xs_sec else 0.0
            u_sec, u_obj = _node_info(inp_obj, str(co.from_node))
            v_sec, v_obj = _node_info(inp_obj, str(co.to_node))
            u_el = float(u_obj.elevation)
            v_el = float(v_obj.elevation)
            u_md = float(getattr(u_obj, "depth_max", 5.0))
            v_md = float(getattr(v_obj, "depth_max", 5.0))
            z1 = u_el + float(co.offset_upstream or 0.0)
            z2 = v_el + float(co.offset_downstream or 0.0)
            cover_u = (u_el + u_md) - (z1 + d) if u_sec != "OUTFALLS" else 999.0
            cover_v = (v_el + v_md) - (z2 + d) if v_sec != "OUTFALLS" else 999.0
            slope = (z1 - z2) / float(co.length)
            out[cid] = {
                "diameter_m": d,
                "slope": slope,
                "z1": z1,
                "z2": z2,
                "cover_u": cover_u,
                "cover_v": cover_v,
                "min_cover": min(cover_u, cover_v),
            }
        return out

    def compile(self, patch_specs: str | Patch | dict[str, Any] | list[str | Patch | dict[str, Any]]) -> CompileReport:
        t0 = time.perf_counter()
        if not isinstance(patch_specs, list):
            raw_list = [patch_specs]
        else:
            raw_list = patch_specs

        patches: list[Patch] = []
        errors: list[str] = []
        warnings: list[str] = []
        side_effects: list[dict[str, Any]] = []
        cost_breakdown: list[dict[str, Any]] = []
        total_cost = 0.0

        for item in raw_list:
            try:
                p = parse_patch(item)
                patches.append(p)
            except ValueError as exc:
                errors.append(str(exc))

        if errors:
            return CompileReport(
                passed=False,
                patches=patches,
                errors=errors,
                compile_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        work_inp = copy.deepcopy(self._base_inp)
        touched_conduits: set[str] = set()
        touched_nodes: set[str] = set()
        touched_storages: set[str] = set()
        converted_junctions: set[str] = set()
        drop_steps: list[tuple[str, str, float]] = []  # (node_id, incoming_conduit, drop_m)

        # All endpoints are solved against the original datum. Only then can
        # add_storage be sized at its final water depth.
        conflicts = []
        checks = []
        try:
            state = describe(self, patches)
            ordered = [state[key] for key in sorted(state)]
            pipes = [intent for intent in ordered if intent.kind == "pipe"]
            self._solve_pipe_levels(work_inp, pipes, errors, side_effects, touched_conduits, touched_nodes, drop_steps)
            for intent in ordered:
                if intent.kind == "storage":
                    self._apply_add_storage(work_inp, intent, errors, side_effects,
                                            touched_storages, converted_junctions, conflicts)
                elif intent.kind == "control":
                    name, rule = parse_rule(intent.asset, intent.value, f"ACE_{intent.asset}")
                    work_inp["CONTROLS"][name] = rule
                    side_effects.append(dict(type="control_rule_updated", asset=intent.asset, rule_name=name))
                elif intent.kind == "parameter":
                    self._apply_tune_parameter(work_inp, intent, errors, side_effects)
            if not errors:
                checks = check_intents(self, work_inp, state)
                for row in checks:
                    if not row["passed"]:
                        errors.append(f"工程意图未满足 {row['key']} 目标 {row['expected']} 实际 {row['actual']}")
                        conflicts.append(issue("INTENT_MISMATCH", [row["key"]], row["expected"], row["actual"],
                                               "复核基准高程、曲线和目标值。"))
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            errors.append(str(exc))

        # 汇总去重后的工程造价（按每项最终状态计价，避免同对象多次叠加重复算钱）
        try:
            total_cost = estimate_cost(self.contract, self._base_inp, work_inp, cost_breakdown)
        except ValueError as exc:
            errors.append(f"无法核价 {exc}")

        # 查找因节点标高变化受波及的邻接管段（上下游连锁影响）
        cond_sec = _sec(work_inp, "CONDUITS") or {}
        affected_conduits = set(touched_conduits)
        for cid, co in cond_sec.items():
            if str(co.from_node) in touched_nodes or str(co.to_node) in touched_nodes:
                affected_conduits.add(cid)

        # 执行 10 条核心 GB 50014 规范检查（强制红线 -> errors；推荐黄线 -> warnings）
        self._check_gb50014_rules(
            work_inp=work_inp,
            affected_conduits=affected_conduits,
            touched_conduits=touched_conduits,
            touched_storages=touched_storages,
            drop_steps=drop_steps,
            patches=patches,
            errors=errors,
            warnings=warnings,
            side_effects=side_effects,
        )

        # 补充合同锁定区与物理不变式最终门禁校验
        if not errors:
            self._check_invariants(work_inp, converted_junctions, errors)

        passed = len(errors) == 0
        return CompileReport(
            passed=passed,
            patches=patches,
            errors=errors,
            warnings=warnings,
            side_effects=side_effects,
            estimated_cost_cny=round(total_cost, 2),
            cost_breakdown=cost_breakdown, intent_checks=checks, conflicts=conflicts,
            converted_storage_junctions=converted_junctions,
            compile_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            compiled_inp=work_inp if passed else None,
        )

    # ------------------------------------------------------------------
    # Action implementations
    # ------------------------------------------------------------------

    def _solve_pipe_levels(self, inp, pipes: list[Intent], errors, effects, touched, nodes, steps):
        """The lowest required endpoint fixes the common invert. Other ends use offsets."""
        if not pipes:
            return
        if self.contract.is_section_locked("CONDUITS") or self.contract.is_section_locked("XSECTIONS"):
            errors.append("考场契约锁定了管段断面，禁止执行 upgrade_conduit")
            return
        targets = {}
        drops = {}
        causes = {}
        for pipe_target in pipes:
            cid = pipe_target.asset
            if cid not in inp["CONDUITS"] or cid not in inp["XSECTIONS"]:
                errors.append(f"管段 {cid!r} 不存在")
                continue
            pipe, xs = inp["CONDUITS"][cid], inp["XSECTIONS"][cid]
            size, align = pipe_target.value
            label, diameter = self.contract.resolve_diameter(size)
            old = float(xs.height)
            if diameter < old - 1e-6:
                errors.append(f"管段 {cid} 禁止缩径 ({old} m -> {diameter} m)")
                continue
            if diameter < float(self.contract.mandatory_rules.get("min_diameter_m", .30)) - 1e-6:
                errors.append(f"管段 {cid} 目标管径低于最小管径")
                continue
            delta = diameter - old if align == "crown" else 0.0
            targets[cid] = delta
            touched.add(cid)
            xs.height = diameter
            effects.append(dict(type="conduit_upgraded", conduit=cid, old_diameter_m=old,
                                new_diameter_m=diameter, dn_label=label, align=align))
            for nid, offset in ((pipe.from_node, pipe.offset_upstream), (pipe.to_node, pipe.offset_downstream)):
                need = round(delta - float(offset or 0.0), 9)
                if need > drops.get(nid, 0.0):
                    drops[nid] = need
                    causes[nid] = cid
        for nid, drop in sorted(drops.items()):
            sec, obj = _node_info(inp, nid)
            if sec == "OUTFALLS":
                errors.append(f"管段 {causes[nid]} 需要降低锁定排口 {nid}，请改用 invert")
                return
            old = float(obj.elevation)
            ground = old + float(obj.depth_max)
            obj.elevation = round(old - drop, 9)
            obj.depth_max = round(ground - obj.elevation, 9)
            nodes.add(nid)
            effects.append(dict(type="node_invert_drop", node=nid, triggered_by=causes[nid],
                                invert_drop_m=drop, old_elevation_m=old, new_elevation_m=obj.elevation,
                                ground_elevation_preserved_m=ground))
        for cid, pipe in inp["CONDUITS"].items():
            u, v = pipe.from_node, pipe.to_node
            delta = targets.get(cid, 0.0)
            if cid in targets:
                pipe.offset_upstream = max(0.0, round(pipe.offset_upstream + drops.get(u, 0.0) - delta, 9))
            elif u in drops:
                # Existing untreated outlets follow the lowered node; report their new slope.
                effects.append(dict(type="downstream_slope_shift", node=u, conduit=cid,
                                    detail=f"节点 {u} 降低 {drops[u]:.4f} m，复核 {cid} 坡度"))
            if cid in targets or v in drops:
                old = pipe.offset_downstream
                pipe.offset_downstream = max(0.0, round(old + drops.get(v, 0.0) - delta, 9))
                if pipe.offset_downstream > old + 1e-6:
                    steps.append((v, cid, pipe.offset_downstream))
                    effects.append(dict(type="upstream_drop_step", node=v, conduit=cid,
                                        drop_step_m=pipe.offset_downstream,
                                        detail=f"保持来水管 {cid} 在 {v} 的目标高程"))

    @staticmethod
    def _free_curve_name(curves, node):
        taken = {name.casefold() for name in curves}
        seed = f"ST_{node}"[:31]
        result = seed
        count = 0
        while result.casefold() in taken:
            count += 1
            suffix = f"_{count}"
            result = seed[:31-len(suffix)] + suffix
        return result

    def _apply_add_storage(
        self,
        inp_obj: Any,
        intent: Intent,
        errors: list[str],
        side_effects: list[dict[str, Any]],
        touched_storages: set[str],
        converted_junctions: set[str],
        conflicts: list[dict[str, Any]],
    ) -> None:
        at, vol = intent.asset, intent.value

        if self.contract.is_section_locked("STORAGE") or self.contract.is_section_locked("CURVES"):
            errors.append("考场契约锁定了调蓄池，禁止执行 add_storage")
            return
        if not math.isfinite(vol) or vol <= 0.0:
            errors.append(f"add_storage({at}) 新增容积必须 > 0 m³，当前={vol}")
            return

        stor_sec = _sec(inp_obj, "STORAGE")
        junc_sec = _sec(inp_obj, "JUNCTIONS")
        curves_sec = _sec(inp_obj, "CURVES")

        if stor_sec is not None and at in stor_sec:
            so = stor_sec[at]
            old_vol = _compute_storage_volume_m3(self._base_inp, at)
            implicit = _compute_storage_volume_m3(inp_obj, at) - old_vol
            if implicit > vol + VOLUME_EPS:
                triggers = [e["triggered_by"] for e in side_effects
                            if e["type"] == "node_invert_drop" and e["node"] == at]
                path = [*("pipe:" + cid for cid in triggers), f"node:{at}.depth_max", f"storage:{at}.added_m3"]
                conflicts.append(issue("STORAGE_MINIMUM", path, vol, round(implicit, 8),
                                       "改用管底平接，减小扩径幅度，或明确提高目标库容。"))
                errors.append(f"调蓄池 {at} 降底已增加 {implicit:.6g} m³，超出指定 {vol:.6g} m³，增容不能减小原断面")
                return
            d_max = float(so.depth_max)
            add_area = max(0.0, vol - implicit) / d_max
            if str(so.kind).upper() == "TABULAR":
                cname = str(so.data)
                if curves_sec is None or cname not in curves_sec:
                    errors.append(f"调蓄池 {at} 关联曲线 {cname!r} 缺失")
                    return
                if sum(t.kind == "TABULAR" and t.data == cname for t in self._base_inp["STORAGE"].values()) > 1:
                    private = self._free_curve_name(curves_sec, at)
                    curves_sec[private] = Curve(name=private, kind="STORAGE", points=copy.deepcopy(curves_sec[cname].points))
                    side_effects.append(dict(type="curve_detached", node=at, source=cname, curve=private))
                    cname = so.data = private
                pts = curves_sec[cname].points
                curves_sec[cname].points = [[float(h), float(a) + add_area] for h, a in pts]
            else:
                data = list(so.data) if isinstance(so.data, (list, tuple)) else [0.0, 0.0, 0.0]
                while len(data) < 3:
                    data.append(0.0)
                data[2] = float(data[2]) + add_area
                so.data = tuple(data)
            new_vol = _compute_storage_volume_m3(inp_obj, at)
            touched_storages.add(at)
            side_effects.append(
                {
                    "type": "storage_expanded",
                    "node": at,
                    "old_volume_m3": round(old_vol, 1),
                    "added_volume_m3": round(vol, 1),
                    "new_volume_m3": round(new_vol, 1),
                }
            )
            return

        if junc_sec is not None and at in junc_sec:
            jo = junc_sec[at]
            d_max = float(jo.depth_max)
            if d_max <= 0.1:
                errors.append(f"检查井 {at} 有效井深过小 ({d_max} m)，无法原地改建为调蓄池")
                return
            area = vol / d_max
            curve_name = self._free_curve_name(curves_sec, at)
            if curves_sec is not None:
                curves_sec[curve_name] = Curve(name=curve_name, kind="STORAGE", points=[[0.0, area], [d_max, area]])
            del junc_sec[at]
            stor_sec[at] = Storage(
                name=at,
                elevation=float(jo.elevation),
                depth_max=d_max,
                depth_init=float(jo.depth_init),
                kind="TABULAR",
                data=curve_name,
                depth_surcharge=0.0,
                frac_evaporation=0.0,
            )
            converted_junctions.add(at)
            touched_storages.add(at)
            side_effects.append(
                {
                    "type": "junction_converted_to_storage",
                    "node": at,
                    "added_volume_m3": round(vol, 1),
                    "equivalent_area_m2": area,
                    "depth_max_m": d_max,
                }
            )
            return

        errors.append(f"add_storage 失败：节点 {at!r} 在 [STORAGE] 与 [JUNCTIONS] 中均不存在")

    @staticmethod
    def _apply_tune_parameter(
        inp_obj: Any, intent: Intent, errors: list[str], side_effects: list[dict[str, Any]],
    ) -> None:
        """Bounds, aliases and section permissions have already been checked by describe()."""
        domain, obj_id = intent.asset.split(":", 1)
        section = _sec(inp_obj, PARAM_SECTIONS[domain])
        if section is None or obj_id not in section:
            errors.append(f"tune_parameter 目标对象 {intent.asset!r} 不存在")
            return
        obj = section[obj_id]
        old = getattr(obj, intent.field)
        setattr(obj, intent.field, intent.value)
        side_effects.append(dict(type="parameter_tuned", target=intent.asset, field=intent.field,
                                 old_value=old, new_value=intent.value))

    # ------------------------------------------------------------------
    # Cost & GB 50014 Rule Audit
    # ------------------------------------------------------------------

    def _check_gb50014_rules(
        self,
        work_inp: Any,
        affected_conduits: set[str],
        touched_conduits: set[str],
        touched_storages: set[str],
        drop_steps: list[tuple[str, str, float]],
        patches: list[Patch],
        errors: list[str],
        warnings: list[str],
        side_effects: list[dict[str, Any]],
    ) -> None:
        mand = self.contract.mandatory_rules
        rec = self.contract.recommended_rules

        cond_sec = _sec(work_inp, "CONDUITS") or {}
        xs_sec = _sec(work_inp, "XSECTIONS") or {}

        min_cover_req = float(mand.get("min_cover_depth_m", 0.70))
        forbid_rev = bool(mand.get("forbid_reverse_slope", True))
        forbid_down_small = bool(mand.get("forbid_downstream_smaller_diameter", True))

        min_slp_by_dn = {str(k).upper(): float(v) for k, v in rec.get("min_slope_permille_by_dn", {}).items()}
        min_vel = float(rec.get("min_full_velocity_mps", 0.75))
        max_vel = float(rec.get("max_velocity_nonmetal_mps", 5.0))
        max_stor = float(rec.get("max_single_storage_m3", 10000.0))
        max_drop = float(rec.get("max_drop_step_m", 0.50))

        # 建邻接出边表，检查上游大管接下游小管
        out_edges: dict[str, list[tuple[str, float]]] = {}
        for cid, co in cond_sec.items():
            if cid in xs_sec:
                out_edges.setdefault(str(co.from_node), []).append((cid, float(xs_sec[cid].height)))

        for cid in sorted(affected_conduits):
            co = cond_sec[cid]
            d_m = float(xs_sec[cid].height)
            dn_lbl, _ = self.contract.resolve_diameter(d_m)
            n_val = float(co.roughness)
            u_node, v_node = str(co.from_node), str(co.to_node)
            u_sec, u_obj = _node_info(work_inp, u_node)
            v_sec, v_obj = _node_info(work_inp, v_node)
            u_el = float(u_obj.elevation)
            v_el = float(v_obj.elevation)
            u_md = float(getattr(u_obj, "depth_max", 5.0))
            v_md = float(getattr(v_obj, "depth_max", 5.0))
            z1 = u_el + float(co.offset_upstream or 0.0)
            z2 = v_el + float(co.offset_downstream or 0.0)
            slope = (z1 - z2) / float(co.length)
            slope_pm = slope * 1000.0
            cover_u = (u_el + u_md) - (z1 + d_m) if u_sec != "OUTFALLS" else 999.0
            cover_v = (v_el + v_md) - (z2 + d_m) if v_sec != "OUTFALLS" else 999.0
            min_cover = min(cover_u, cover_v)

            base_geom = self._baseline_geometry.get(cid, {})
            base_min_cov = base_geom.get("min_cover", 999.0)

            # 1) 强制条款：禁止平坡/反坡
            if forbid_rev and slope <= 1e-6:
                errors.append(
                    f"[GB50014 强制] 管段 {cid} 出现反坡或平坡 (坡度={slope_pm:.2f}‰, 上游底={z1:.2f}m <= 下游底={z2:.2f}m)"
                )

            # 2) 强制条款：管顶最小覆土厚度 0.70m
            # 若为直接改造管段，或因连锁降底导致覆土恶化至低于0.70m，强制否决
            if (cid in touched_conduits and min_cover < min_cover_req - 1e-3) or (
                min_cover < min_cover_req - 1e-3 and min_cover < base_min_cov - 1e-3
            ):
                errors.append(
                    f"[GB50014 强制] 管段 {cid} 最小管顶覆土仅 {min_cover:.2f} m（起点 {cover_u:.2f} m / 终点 {cover_v:.2f} m），低于强制下限 {min_cover_req:.2f} m"
                )

            # 3) 强制条款：禁止上游大管接下游小管（仅检查被本次补丁直接改变管径的上下游衔接）
            if forbid_down_small and v_sec == "JUNCTIONS" and len(out_edges.get(v_node, [])) == 1:
                down_cid, down_d = out_edges[v_node][0]
                if (cid in touched_conduits or down_cid in touched_conduits) and down_d + 1e-3 < d_m:
                    errors.append(
                        f"[GB50014 强制] 管段 {cid}(D={d_m:.2f} m) 接入更小的下游单管 {down_cid}(D={down_d:.2f} m)，违反顺接不缩径规定"
                    )

            # 4) 推荐条款：最小设计坡度
            if dn_lbl and dn_lbl in min_slp_by_dn:
                req_slp = min_slp_by_dn[dn_lbl]
                if 0.0 < slope_pm < req_slp - 1e-3:
                    warnings.append(
                        f"[GB50014 推荐] 管段 {cid} ({dn_lbl}) 坡度变为 {slope_pm:.2f}‰，低于推荐最小坡度 {req_slp:.1f}‰（允许偏离但需写理由）"
                    )

            # 5) 推荐条款：满流估算最小/最大流速
            if slope > 0.0:
                v_full = _manning_full_velocity_mps(d_m, slope, n_val)
                if v_full < min_vel - 1e-3:
                    warnings.append(
                        f"[GB50014 推荐] 管段 {cid} 满流流速约 {v_full:.2f} m/s，低于最小防淤流速 {min_vel:.2f} m/s"
                    )
                elif v_full > max_vel + 1e-3:
                    warnings.append(
                        f"[GB50014 推荐] 管段 {cid} 满流流速约 {v_full:.2f} m/s，高于非金属管防冲上限 {max_vel:.2f} m/s"
                    )

            if cid not in touched_conduits:
                # 将未直接修改但受波及的邻接管段最终水力几何写入连锁清单
                side_effects.append(
                    {
                        "type": "adjacent_conduit_impact",
                        "conduit": cid,
                        "slope_permille": round(slope_pm, 2),
                        "min_cover_m": round(min_cover, 2),
                        "v_full_mps": round(_manning_full_velocity_mps(d_m, max(slope, 0.0), n_val), 2),
                    }
                )

        # 6) 推荐条款：跌水落差预警
        for nid, inc_cid, drop_m in drop_steps:
            if drop_m > max_drop + 1e-3:
                warnings.append(
                    f"[GB50014 推荐] 节点 {nid} 处来水管 {inc_cid} 跌水落差达 {drop_m:.2f} m（> {max_drop:.2f} m），建议设置跌水消能井或说明理由"
                )

        # 7) 推荐条款：单座调蓄池总容积上限
        for sid in sorted(touched_storages):
            tot_v = _compute_storage_volume_m3(work_inp, sid)
            if tot_v > max_stor + 1e-3:
                warnings.append(
                    f"[GB50014 推荐] 调蓄池 {sid} 扩建后总容积达 {tot_v:,.1f} m³，超出单池推荐上限 {max_stor:,.0f} m³"
                )

        if warnings and not any(p.rationale.strip() for p in patches):
            warnings.append("提示：存在规范推荐条款偏离（标黄），提交改造 PR 时需附带工程 rationale 说明。")

    def _check_invariants(
        self,
        work_inp: Any,
        converted_junctions: set[str],
        errors: list[str],
    ) -> None:
        """编译器内兜底检查孔口/堰/泵与检查井物理不变式未被意外破坏."""
        for ltype in self.contract.locked_link_geometry_types:
            b_sec = _sec(self._base_inp, ltype) or {}
            w_sec = _sec(work_inp, ltype) or {}
            if list(b_sec.keys()) != list(w_sec.keys()):
                errors.append(f"锁定设施列表 [{ltype}] 发生异常变动")
        b_junc = _sec(self._base_inp, "JUNCTIONS") or {}
        w_junc = _sec(work_inp, "JUNCTIONS") or {}
        for jid, bj in b_junc.items():
            if jid in converted_junctions:
                continue
            if jid not in w_junc:
                errors.append(f"检查井 {jid} 意外丢失")
                continue
            wj = w_junc[jid]
            if float(wj.area_ponded) > float(bj.area_ponded) + 1e-3:
                errors.append(f"检查井 {jid} Aponded 发生非授权增大")
            if float(wj.depth_surcharge) > float(bj.depth_surcharge) + 1e-3:
                errors.append(f"检查井 {jid} SurDepth 发生非授权增大")
