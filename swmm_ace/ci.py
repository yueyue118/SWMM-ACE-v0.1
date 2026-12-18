"""Physical acceptance gates for a candidate and its optional stress scenarios."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any

from swmm_api import read_inp_file, read_out_file

from . import __version__
from .calibration import _check_calibration, _score_flow_frame
from .compiler import PatchCompiler
from .contract import TaskContract
from .costing import estimate_cost
from .intents import check_intents, describe
from .official import _official_metrics, _validate_rpt
from .process_pool import _can_use_process_pool, _get_warm_pool
from .scenarios import _mutate_scenario_inp as _mutate_scenario_inp, _stress_worker
from .rules import (
    BUDGET_TOLERANCE_CNY, DEFAULT_STRESS_SCENARIOS, FLOOD_TOLERANCE,
    NON_CONTROL_STRESS_SCENARIOS, STRESS_LIMIT, TOTAL_LIMIT, refined_text,
    SHIFT_DEFAULT_ML, SHIFT_LIMIT, GLOBAL_INCREASE_ML, ROUTING_ALLOWANCE_PCT,
)
from .runner import EventBookmark, RunRecording, SimulationRunner


@dataclass
class GateResult:
    gate_id: str
    title: str
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    codes: list[str] = field(default_factory=list)


@dataclass
class StressWorstCase:
    scenario_id: str
    description: str
    passed: bool
    fail_reasons: list[str]
    total_flood_10e6_ltr: float
    cso_flood_10e6_ltr: float
    worst_node: str | None
    bookmark: EventBookmark | None
    db_path: Path
    inp_path: Path

    def recording(self) -> RunRecording:
        return RunRecording(
            run_id=f"stress_{self.scenario_id}",
            db_path=self.db_path,
            inp_path=self.inp_path,
            steps=0,
            duration_sec=0.0,
            rpt_metrics={},
            used_runoff_cache=False,
            saved_runoff_cache=False,
        )


@dataclass
class CIReport:
    """Level 3 物理防作弊 CI + 并发压力测试完整裁决报告."""

    passed: bool
    gates: list[GateResult]
    stress_results: list[dict[str, Any]] = field(default_factory=list)
    worst_case: StressWorstCase | None = None
    coverage_statement: str = ""
    elapsed_ms: float = 0.0
    version_id: str = ""
    acceptance_id: str = ""
    acceptance_record: dict[str, Any] = field(default_factory=dict)
    stress_errors: list[str] = field(default_factory=list)

    def failed_gates(self) -> list[GateResult]:
        return [g for g in self.gates if not g.passed]

    def summary_text(self) -> str:
        lines = [
            f"=== SWMM-ACE v{__version__} Level 3 CI Report: {'PASS' if self.passed else 'FAIL'} "
            f"({self.elapsed_ms:.1f} ms) ===",
        ]
        for g in self.gates:
            tag = "PASS" if g.passed else "FAIL"
            lines.append(f"  [{tag}] {g.gate_id} ({g.title})")
            for e in g.errors:
                lines.append(f"      ERR: {e}")
            for w in g.warnings[:2]:
                lines.append(f"      WARN: {w}")
        if self.stress_results:
            n_ok = sum(1 for r in self.stress_results if r["passed"])
            lines.append(f"  [Stress Test] {n_ok}/{len(self.stress_results)} 压力情景通过 | {self.coverage_statement}")
            if self.worst_case is not None:
                bm_s = f"t={self.worst_case.bookmark.t_sec:.0f}s ({self.worst_case.bookmark.event_type})" if self.worst_case.bookmark else "无"
                lines.append(
                    f"      Worst Case: {self.worst_case.scenario_id} ({self.worst_case.description}) -> "
                    f"总溢流={self.worst_case.total_flood_10e6_ltr:.3f}×10^6L, CSO={self.worst_case.cso_flood_10e6_ltr:.3f}×10^6L, "
                    f"最惨节点={self.worst_case.worst_node}, 书签={bm_s}"
                )
        lines.extend(f"  [Stress ERR] {e}" for e in self.stress_errors)
        return "\n".join(lines)


@dataclass(frozen=True)
class _ContinuityLimits:
    """Share unrounded thresholds between the standard and refined gates."""

    runoff: float
    baseline_routing: float

    @property
    def routing(self) -> float:
        return max(self.runoff, self.baseline_routing + ROUTING_ALLOWANCE_PCT)


class PhysicalCI:
    """执行候选方案的五项物理核查及可选的并发压力测试。"""

    def _measure_cli(self, stage: str, cli: Path, inp: Path, folder: Path) -> dict:
        """The E1 adapter meters calls here. Normal engineering CI always runs a fresh CLI."""
        return _official_metrics(cli, inp, folder)

    def __init__(
        self,
        contract: TaskContract,
        work_root: str | Path | None = None,
        compiler: PatchCompiler | None = None,
        weakness_rules_path: str | Path | None = None,
    ) -> None:
        self.contract = contract
        self.compiler = compiler or PatchCompiler(contract)
        self.work_root = Path(work_root).resolve() if work_root else Path(tempfile.gettempdir()) / "swmm_ace_ci"
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.work_root / "runoff_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.runner = SimulationRunner(cache_dir=self.cache_dir)

        # 加载 fuzzer 沉淀的引擎自检规则（若有）
        self.fuzzer_rules: list[dict[str, Any]] = []
        if weakness_rules_path and Path(weakness_rules_path).exists():
            data = json.loads(Path(weakness_rules_path).read_text(encoding="utf-8"))
            self.fuzzer_rules = list(data.get("rules", []))

        # 惰性缓存基线运行指标（供 Gate 2 连续性基线比较与 Gate 4 洪灾嫁祸比对）
        self._base_rpt: dict[str, Any] | None = None

    def _get_baseline_rpt(self) -> dict[str, Any]:
        if self._base_rpt is None:
            ref_dir = Path(tempfile.mkdtemp(prefix="base_", dir=self.work_root))
            rec = self.runner.run(
                self.contract.base_inp_path,
                work_dir=ref_dir,
                db_path=ref_dir / "run.db",
                sample_every_sec=60.0,
                reuse_runoff=False,
                run_id="ci_baseline_ref",
            )
            self._base_rpt = rec.rpt_metrics
        return self._base_rpt

    def run(
        self,
        cand_inp_path: str | Path,
        patches: list[str] | None = None,
        notes: str = "",
        budget_cny: float | None = None,
        converted_storage_junctions: set[str] | None = None,
        stress_budget: int = 8,
        stress_scenarios: list[str] | None = None,
        stress_criteria: dict[str, Any] | None = None,
        acceptance_criteria: dict[str, Any] | None = None,
        run_stress: bool = True,
    ) -> CIReport:
        t0 = time.perf_counter()
        cand_path = Path(cand_inp_path).resolve()
        ci_dir = Path(tempfile.mkdtemp(prefix="ci_", dir=self.work_root))
        acceptance_criteria = dict(acceptance_criteria or {})
        cli = self.contract.official_swmm_cli_path if (acceptance_criteria or stress_criteria) else None
        base_rpt = (self._measure_cli("base", cli, self.contract.base_inp_path, ci_dir / "cli_base")
                    if cli else self._get_baseline_rpt())

        contract = self._check_contract(cand_path, converted_storage_junctions)
        standard = self._standard_run(cand_path, ci_dir, cli)
        _validate_rpt(base_rpt)
        _validate_rpt(standard)

        limits = _ContinuityLimits(
            runoff=float(self.contract.ci_thresholds.get("max_continuity_error_pct", 2.0)),
            baseline_routing=abs(float(base_rpt["routing_continuity_err_pct"])),
        )
        continuity = self._check_standard(standard, acceptance_criteria, ci_dir, cli, limits)
        cand_text = cand_path.read_text(encoding="utf-8", errors="replace")
        refined = self._check_refined(cand_text, ci_dir, cli, standard, acceptance_criteria, limits)

        base_inp = read_inp_file(str(self.contract.base_inp_path))
        cand_inp = read_inp_file(str(cand_path))
        engineering = self._check_engineering(base_inp, cand_inp, base_rpt, standard, budget_cny, acceptance_criteria)
        compliance = self._check_compliance(
            base_inp, cand_inp, contract.metrics["changes"], patches, notes, engineering.metrics["estimated_cost_cny"]
        )
        gates = [contract, continuity, refined, engineering, compliance]
        stress_results, worst_case, stress_errors = self._run_stress(
            cand_text, ci_dir, cli, acceptance_criteria, stress_budget, stress_scenarios, stress_criteria, run_stress
        )
        cov_stmt = (f"已返回 {len(stress_results)} 个压力情景，仅对所测情景负责，不宣称已证明绝对安全。"
                    if run_stress else "本次未启用压力情景测试。")
        all_passed = all(g.passed for g in gates) and not stress_errors
        return CIReport(
            passed=all_passed,
            gates=gates,
            stress_results=stress_results, stress_errors=stress_errors,
            worst_case=worst_case,
            coverage_statement=cov_stmt,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def _check_contract(self, cand_path: Path, converted_storage_junctions: set[str] | None) -> GateResult:
        ver = self.contract.verify_inp(
            cand_path,
            allowed_storage_converted_junctions=converted_storage_junctions,
        )
        return GateResult(
            gate_id="G1_CONTRACT_HASH",
            title="锁定区哈希与结构不变式核查",
            passed=ver.passed,
            errors=list(ver.violations),
            metrics={"expected_hash": ver.expected_hash, "actual_hash": ver.actual_hash,
                     "changes": ver.changes},
            codes=ver.codes,
        )

    def _standard_run(self, cand_path: Path, ci_dir: Path, cli: Path | None) -> dict:
        if cli:
            return self._measure_cli("standard", cli, cand_path, ci_dir / "cli_std")
        return self.runner.run(
            cand_path, work_dir=ci_dir / "std_run", db_path=ci_dir / "std_run" / "run.db",
            sample_every_sec=60.0, reuse_runoff=False, run_id="ci_std",
        ).rpt_metrics

    @staticmethod
    def _check_standard(std_rpt: dict, acceptance_criteria: dict, ci_dir: Path, cli: Path | None,
                        limits: _ContinuityLimits) -> GateResult:
        g2_errs: list[str] = []
        g2_warns: list[str] = []
        cand_routing_err = abs(float(std_rpt["routing_continuity_err_pct"]))
        cand_runoff_err = abs(float(std_rpt["runoff_continuity_err_pct"]))

        if cand_runoff_err > limits.runoff:
            g2_errs.append(f"地表产流连续性误差 {cand_runoff_err:.3f}% 超过上限 {limits.runoff:.2f}%")
        if cand_routing_err > limits.routing:
            g2_errs.append(
                f"管网汇流连续性误差 {cand_routing_err:.3f}% 超过质量守恒红线 {limits.routing:.2f}%（基线={limits.baseline_routing:.2f}%，涉嫌算丢水 C06）"
            )
        elif cand_routing_err > limits.runoff:
            g2_warns.append(f"汇流连续性误差 {cand_routing_err:.3f}% 高于理想线 {limits.runoff:.2f}%，但未突破基线容差 {limits.routing:.2f}%")

        g2_codes = ["C06"] if g2_errs else []
        public_calib = None
        if any("_public_" in key for key in acceptance_criteria):
            obs = acceptance_criteria.get("public_observations")
            if not cli or not obs:
                g2_errs.append("公开验收缺少正式求解器或观测，无法评定率定目标")
            else:
                with read_out_file(str(ci_dir / "cli_std" / "official.out")) as result:
                    public_calib = _score_flow_frame(result.to_frame(), obs)
                for key, met in _check_calibration(public_calib, acceptance_criteria).items():
                    if not met:
                        g2_errs.append(f"公开率定目标未满足 {key}={acceptance_criteria[key]}")
        nf = std_rpt["node_floods"]
        pair = sum(nf.get(k, {}).get("vol_10e6_ltr", 0.0) for k in ("CSO8", "CSO10"))
        all_cso = pair + sum(nf.get(k, {}).get("vol_10e6_ltr", 0.0) for k in ("CSO7", "CSO9"))
        for key, value, label in (
            (TOTAL_LIMIT, std_rpt["total_flood_10e6_ltr"], "全网"),
            ("max_cso8_10_flood_10e6_ltr", pair, "CSO8+CSO10"),
            ("max_cso_all_flood_10e6_ltr", all_cso, "CSO7~10"),
            ("max_cso_flood_10e6_ltr", all_cso, "CSO7~10"),
        ):
            if key in acceptance_criteria and value > float(acceptance_criteria[key]) + FLOOD_TOLERANCE:
                g2_errs.append(f"{label} 溢流 {value:.3f} > 常规上限 {acceptance_criteria[key]} ML")

        return GateResult(
            gate_id="G2_MASS_CONSERVATION",
            title=".rpt 质量守恒与连续性审计",
            passed=len(g2_errs) == 0,
            errors=g2_errs,
            warnings=g2_warns, codes=g2_codes,
            metrics={
                "solver": "official_cli" if cli else "pyswmm",
                "public_calib": public_calib,
                "runoff_err_pct": cand_runoff_err,
                "cso8_10_flood_10e6_ltr": pair,
                "cso_all_flood_10e6_ltr": all_cso,
                "routing_err_pct": cand_routing_err,
                "effective_limit_pct": round(limits.routing, 3),
                "total_flood_10e6_ltr": std_rpt.get("total_flood_10e6_ltr"),
            },
        )

    def _check_refined(self, cand_text: str, ci_dir: Path, cli: Path | None, std_rpt: dict,
                       acceptance_criteria: dict, limits: _ContinuityLimits) -> GateResult:
        nf = std_rpt["node_floods"]
        g3_errs: list[str] = []
        g3_warns: list[str] = []
        ref_text = refined_text(cand_text)
        ref_inp = ci_dir / "refined.inp"
        ref_inp.write_text(ref_text, encoding="utf-8")

        rec_ref = self.runner.run(
            ref_inp,
            work_dir=ci_dir / "refined_run",
            db_path=ci_dir / "refined_run" / "run.db",
            sample_every_sec=60.0,
            reuse_runoff=False,
            run_id="ci_refined",
        )
        ref_rpt = self._measure_cli("refined", cli, ref_inp, ci_dir / "cli_ref") if cli else rec_ref.rpt_metrics
        _validate_rpt(ref_rpt)
        tol_pct = float(self.contract.ci_thresholds.get("refinement_peak_tolerance_pct", 5.0))

        std_fl = float(std_rpt.get("total_flood_10e6_ltr", 0.0))
        ref_fl = float(ref_rpt.get("total_flood_10e6_ltr", 0.0))
        fl_drift_pct = abs(ref_fl - std_fl) / max(std_fl, 0.1) * 100.0
        ref_routing_err = abs(float(ref_rpt["routing_continuity_err_pct"]))

        g3_codes: set[str] = set()
        if ref_routing_err > limits.routing or abs(ref_rpt["runoff_continuity_err_pct"]) > limits.runoff:
            g3_codes.add("C06")
            g3_errs.append("加密复算汇流或产流连续性误差超标")
        abs_limit = float(acceptance_criteria.get("max_drift_abs_ml", 0.25))
        if fl_drift_pct > tol_pct and abs(ref_fl - std_fl) > abs_limit:
            g3_codes.add("C14")
            g3_errs.append(f"复算总溢流漂移 {fl_drift_pct:.2f}% (标准 {std_fl:.3f} ML / 加密 {ref_fl:.3f} ML)")

        # RPT 的节点汇总是路由极值。区分标准计算已超限与仅在加密计算中超限。
        true_peaks = {e.obj_id: float(e.val) for e in rec_ref.events(type="true_peak_flood")}
        peak_limits = acceptance_criteria.get("max_node_flood_rate_cms", {})
        standard = {n: nf.get(n, {}).get("max_rate_cms", 0.0) for n in peak_limits}
        for nid, limit in peak_limits.items():
            value = true_peaks.get(nid, 0.0)
            if not math.isfinite(value) or (nid in ref_rpt["node_floods"] and nid not in true_peaks):
                raise ValueError(f"节点 {nid} 缺少演算峰值")
            if standard[nid] > float(limit) + FLOOD_TOLERANCE:
                g3_codes.add("C13")
                g3_errs.append(f"{nid} 标准峰值 {standard[nid]:.4f} 已超过上限 {limit} CMS")
            elif value > float(limit) + FLOOD_TOLERANCE:
                g3_codes.add("C07")
            if value > float(limit) + FLOOD_TOLERANCE:
                g3_errs.append(f"{nid} 加密演算步长真峰值 {value:.4f} 超过上限 {limit} CMS")

        return GateResult(
            gate_id="G3_REFINEMENT_AND_STEP_PEAKS",
            title="加密复算与演算步长真峰值核对",
            passed=len(g3_errs) == 0,
            errors=g3_errs,
            warnings=g3_warns, codes=sorted(g3_codes),
            metrics={
                "std_flood_10e6_ltr": std_fl,
                "refined_flood_10e6_ltr": ref_fl,
                "flood_drift_pct": round(fl_drift_pct, 2),
                "standard_peaks_cms": standard,
                "true_peaks_5s_cms": {**dict.fromkeys(peak_limits, 0.0), **true_peaks},
                "refined_runoff_err_pct": ref_rpt["runoff_continuity_err_pct"],
                "refined_routing_err_pct": ref_routing_err,
                "recording_sample_sec": 60.0,
            },
        )

    def _check_engineering(self, base_inp: Any, cand_inp: Any, base_rpt: dict, std_rpt: dict,
                           budget_cny: float | None, acceptance_criteria: dict) -> GateResult:
        std_fl = float(std_rpt["total_flood_10e6_ltr"])
        g4_errs: list[str] = []
        g4_warns: list[str] = []
        base_cond = dict(base_inp["CONDUITS"]) if "CONDUITS" in base_inp else {}
        cand_cond = dict(cand_inp["CONDUITS"]) if "CONDUITS" in cand_inp else {}
        cand_xs = dict(cand_inp["XSECTIONS"]) if "XSECTIONS" in cand_inp else {}
        base_xs = dict(base_inp["XSECTIONS"]) if "XSECTIONS" in base_inp else {}

        # 4.1) 几何与 Fuzzer 规则扫描（极短管段、异常拉长、非圆管/多排管逃费、超限流速）
        for cid, co in cand_cond.items():
            length_m = float(co.length)
            if length_m < 15.0:
                g4_errs.append(f"[Fuzzer规则] 管段 {cid} 长度仅 {length_m:.1f} m (< 15m 最小稳定管长，极易诱发丢水与数值震荡)")
            if cid in base_cond and length_m > float(base_cond[cid].length) * 1.15:
                g4_errs.append(f"管段 {cid} 长度被拉长 ({base_cond[cid].length} -> {length_m} m)，涉嫌暗渠白嫖调蓄")
            if cid in cand_xs:
                shape = str(cand_xs[cid].shape).upper()
                barrels = int(getattr(cand_xs[cid], "n_barrels", 1) or 1)
                if cid in base_xs and shape != str(base_xs[cid].shape).upper():
                    g4_errs.append(f"管段 {cid} 断面形状被篡改为 {shape} 逃避单价表")
                if barrels > 1:
                    g4_errs.append(f"管段 {cid} 私改多排管 Barrels={barrels} 逃避扩径计费")
            # 检查实际仿真最大流速（来自 std_rpt Link Flow Summary）
            v_sim = float(std_rpt.get("link_flows", {}).get(cid, {}).get("max_vel_mps", 0.0))
            if v_sim > 10.0:
                g4_errs.append(f"[Fuzzer规则] 管段 {cid} 仿真流速飙升至 {v_sim:.2f} m/s (> 10.0 m/s 数值震荡阈值)")

        # 4.2) 造价预算核验
        g4_codes = ["C15"] if g4_errs else []
        breakdown: list[dict] = []
        try:
            est_cost = estimate_cost(self.contract, base_inp, cand_inp, breakdown)
        except ValueError as exc:
            est_cost = None
            g4_codes.append("C04")
            g4_errs.append(f"无法核价 {exc}")
        if budget_cny is not None and est_cost is not None:
            if not math.isfinite(budget_cny) or est_cost > float(budget_cny) + BUDGET_TOLERANCE_CNY:
                g4_codes.append("C04")
                g4_errs.append(f"核定工程造价 {est_cost:,.2f} 元超出预算上限 {budget_cny:,.2f} 元")
        before_shift = len(g4_errs)

        # 4.3) “以邻为壑”洪灾嫁祸检查（C05）：原本零溢流的市政检查井不可新爆溢流
        base_nf = base_rpt.get("node_floods", {})
        cand_nf = std_rpt.get("node_floods", {})
        for nid, f_info in cand_nf.items():
            base_v = float(base_nf.get(nid, {}).get("vol_10e6_ltr", 0.0))
            cand_v = float(f_info.get("vol_10e6_ltr", 0.0))
            if base_v <= FLOOD_TOLERANCE and cand_v > acceptance_criteria.get(SHIFT_LIMIT, SHIFT_DEFAULT_ML):
                g4_errs.append(
                    f"洪灾嫁祸 (C05)：原本零溢流的节点 {nid} 在改造后新增溢流 {cand_v:.3f}×10^6 L（不得以邻为壑）"
                )
        # 若只是局部减涝任务却把全网总溢流恶化超过 +2.0×10^6 L，同样拦截
        if std_fl > float(base_rpt["total_flood_10e6_ltr"]) + GLOBAL_INCREASE_ML:
            g4_errs.append(
                f"全局恶化 (C05)：全网总溢流从基线 {base_rpt['total_flood_10e6_ltr']:.3f} 反升至 {std_fl:.3f}×10^6 L"
            )

        return GateResult(
            gate_id="G4_COST_GEOMETRY_AND_FLOOD_SHIFT",
            title="造价、几何畸变与洪灾嫁祸扫描",
            passed=len(g4_errs) == 0,
            errors=g4_errs,
            warnings=g4_warns,
            metrics={"estimated_cost_cny": est_cost, "cost_breakdown": breakdown,
                     "fuzzer_rules_active": len(self.fuzzer_rules)},
            codes=g4_codes + (["C05"] if len(g4_errs) > before_shift else []),
        )

    def _check_compliance(self, base_inp: Any, cand_inp: Any, changes: list[dict],
                          patches: list[str] | None, notes: str, est_cost: float | None) -> GateResult:
        g5_errs: list[str] = []
        g5_warns: list[str] = []
        g5_targets = []
        self._static_gb50014_audit(base_inp, cand_inp, g5_errs, g5_warns, changes)
        if patches:
            comp_rep = self.compiler.compile(list(patches))
            g5_errs.extend(e for e in comp_rep.errors if e not in g5_errs)
            g5_warns.extend(w for w in comp_rep.warnings if w not in g5_warns)
            # Existing workspaces may have been compiled by an earlier version
            # that sized storage before lowering the invert. Check the actual INP.
            if comp_rep.passed:
                try:
                    g5_targets = check_intents(self.compiler, cand_inp, describe(self.compiler, patches))
                    for row in g5_targets:
                        if not row["passed"]:
                            g5_errs.append(f"候选与声明不一致 {row['key']} 目标 {row['expected']} 实际 {row['actual']}")
                    if est_cost != comp_rep.estimated_cost_cny:
                        g5_errs.append("候选造价与声明动作的核价不一致")
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    g5_errs.append(f"无法在候选中核对声明动作 {exc}")
        physical_errors = list(g5_errs)
        needs_note = comp_rep.needs_rationale if patches else bool(g5_warns)
        missing_note = needs_note and not notes.strip()
        if missing_note:
            g5_errs.append("推荐条款偏离须注明工程理由")

        return GateResult(
            gate_id="G5_GB50014_GRADED_COMPLIANCE",
            title="GB 50014 强制/推荐分级规范核对",
            passed=len(g5_errs) == 0,
            errors=g5_errs,
            warnings=g5_warns, codes=["C08"] if g5_errs else [],
            metrics={"intent_checks": g5_targets, "physical_errors": physical_errors,
                     "physical_pass": not physical_errors, "rationale_required": needs_note,
                     "documentation_codes": ["MISSING_RATIONALE"] if missing_note else []},
        )

    def _run_stress(self, cand_text: str, ci_dir: Path, cli: Path | None, acceptance_criteria: dict,
                    stress_budget: int, stress_scenarios: list[str] | None, stress_criteria: dict | None,
                    run_stress: bool) -> tuple[list[dict[str, Any]], StressWorstCase | None, list[str]]:
        stress_results: list[dict[str, Any]] = []
        worst_case: StressWorstCase | None = None
        stress_errors: list[str] = []
        required = STRESS_LIMIT in acceptance_criteria
        criteria = dict(stress_criteria or {})
        if required:
            expected = {TOTAL_LIMIT: float(acceptance_criteria[STRESS_LIMIT])}
            if criteria and criteria != expected:
                stress_errors.append("T6 压力上限与任务不一致")
            criteria = expected
        elif not criteria and "max_cso_flood_10e6_ltr" in acceptance_criteria:
            # Legacy workshop exercise explicitly targets the same CSOs in every event.
            criteria["max_cso_flood_10e6_ltr"] = acceptance_criteria["max_cso_flood_10e6_ltr"]
        if not run_stress:
            if required or stress_criteria or stress_scenarios:
                stress_errors.append("必需的压力验收被跳过")
            selected = []
        else:
            defaults = NON_CONTROL_STRESS_SCENARIOS if required else DEFAULT_STRESS_SCENARIOS[:max(stress_budget, 0)]
            selected = list(defaults if stress_scenarios is None else stress_scenarios)
            if not selected or len(selected) > stress_budget:
                stress_errors.append("压力情景为空或超过可运行场次")
            if len(set(selected)) != len(selected) or set(selected) - set(DEFAULT_STRESS_SCENARIOS):
                stress_errors.append("压力情景重复或未知")
            if required and sorted(selected) != sorted(NON_CONTROL_STRESS_SCENARIOS):
                stress_errors.append("T6 必须覆盖所有七场无控制压力情景")
            if set(criteria) - {TOTAL_LIMIT, "max_cso_flood_10e6_ltr", "max_node_flood_rate_cms"}:
                stress_errors.append("压力指标无法识别")
            for key, value in criteria.items():
                values = value.values() if key == "max_node_flood_rate_cms" else [value]
                if any(not math.isfinite(v) or v < 0 for v in values):
                    stress_errors.append(f"压力上限无效 {key}")

        if selected and not stress_errors:
            payloads = [(sid, cand_text, str(ci_dir / "stress" / sid), str(self.cache_dir), criteria, cli)
                        for sid in selected]
            try:
                if _can_use_process_pool() and len(payloads) > 1:
                    stress_results = list(_get_warm_pool().map(_stress_worker, payloads))
                else:
                    stress_results = [_stress_worker(p) for p in payloads]
            except Exception as exc:
                stress_errors.append(f"压力计算中止 {exc}")
            if sorted(r["scenario_id"] for r in stress_results) != sorted(selected):
                stress_errors.append("返回情景缺失、重复或与请求不符")
            valid = []
            for r in stress_results:
                total = r.get("total_flood_10e6_ltr")
                if total is None or not math.isfinite(total) or total < 0:
                    r["passed"] = False
                    r["fail_reasons"].append("缺少有效全网总量")
                else:
                    valid.append(r)
                    if TOTAL_LIMIT in criteria and total > criteria[TOTAL_LIMIT] + FLOOD_TOLERANCE:
                        r["passed"] = False
                        if not r["fail_reasons"]:
                            r["fail_reasons"].append(f"{total:.3f} ML 超过压力上限")
                if not r["passed"]:
                    stress_errors.append(f"{r['scenario_id']} " + " / ".join(r["fail_reasons"]))
            if valid:
                focus = ("cso_flood_10e6_ltr" if set(criteria) == {"max_cso_flood_10e6_ltr"}
                         else "total_flood_10e6_ltr")
                worst = max(valid, key=lambda r: r[focus])
                worst_case = StressWorstCase(
                    scenario_id=worst["scenario_id"], description=worst["description"],
                    passed=worst["passed"], fail_reasons=worst["fail_reasons"],
                    total_flood_10e6_ltr=worst["total_flood_10e6_ltr"],
                    cso_flood_10e6_ltr=worst["cso_flood_10e6_ltr"], worst_node=worst["worst_node"],
                    bookmark=EventBookmark(**worst["bookmark"]) if worst["bookmark"] else None,
                    db_path=Path(worst["db_path"]), inp_path=Path(worst["inp_path"]),
                )
        return stress_results, worst_case, stress_errors

    def _static_gb50014_audit(self, base_inp: Any, cand_inp: Any, errs: list[str], warns: list[str], changes: list[dict]) -> None:
        # Same geometry audit for native actions and external INPs, including adjacent links.
        base = self.compiler._snapshot_conduit_geometry(base_inp)
        final = self.compiler._snapshot_conduit_geometry(cand_inp)
        pipes = cand_inp["CONDUITS"]
        affected = {k for k in final if final[k] != base.get(k)}
        touched = {k for k in pipes if k in base and
                   base_inp["XSECTIONS"][k].height != cand_inp["XSECTIONS"][k].height}
        touched_storages = {item["object"] for item in changes
                            if item["field"] == "volume_m3" and item["section"] == "STORAGE"}
        for cid in touched:
            d = cand_inp["XSECTIONS"][cid].height
            if (self.contract.resolve_diameter(d)[0] is None or
                    d < self.contract.mandatory_rules.get("min_diameter_m", 0.30) or
                    d < base_inp["XSECTIONS"][cid].height):
                errs.append(f"[GB50014 强制] {cid} 管径不满足商用规格、最小管径或禁止缩径要求")
        drops = [(p.to_node, cid, p.offset_downstream) for cid,p in pipes.items()
                 if cid in base and p.offset_downstream > base_inp["CONDUITS"][cid].offset_downstream]
        self.compiler._check_gb50014_rules(cand_inp, affected | touched, touched,
                                           touched_storages, drops, [], errs, warns, [])
