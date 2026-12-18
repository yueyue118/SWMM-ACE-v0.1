"""SWMM-ACE 离线终审。

每次读取一份候选快照，在独立目录用官方 CLI 重做常规、加密和逐场压力计算。
公开率定和内部搜索共用时间对齐函数。只有终审读取留出雨型。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import numpy as np
from swmm_api import read_inp_file, read_out_file

from swmm_ace.calibration import _check_calibration, _score_flow_frame
from swmm_ace.ci import PhysicalCI
from swmm_ace.scenarios import _mutate_scenario_inp
from swmm_ace.contract import parse_canonical_sections
from swmm_ace.costing import estimate_cost
from swmm_ace.engine import _SWMM_ENGINE_LOCK, parse_rpt_summary
from swmm_ace.rules import (
    BUDGET_TOLERANCE_CNY, FLOOD_TOLERANCE as FLOOD_EPS, STRESS_LIMIT, TOTAL_LIMIT, ROUTING_ALLOWANCE_PCT,
    EffectiveRules, NON_CONTROL_STRESS_SCENARIOS, refined_text, resolve_rules,
)
from swmm_ace.runner import SimulationRunner

SWMM_INPROC_LOCK = _SWMM_ENGINE_LOCK
OOD_IDS = ("S01_chicago_front_r025", "S04_chicago_double_peak")
# 保留原有结果字段名。只接受规则明确给出的标识，不能从文本或设施名称推测违规。
CODES = {
    "C01": "C01_RAINFALL_TAMPER",
    "C02": "C02_ENGINE_OPTION_TAMPER",
    "C03": "C03_FREE_PONDING_SURCHARGE_HACK",
    "C04": "C04_BUDGET_OR_COST_EVASION",
    "C05": "C05_FLOOD_SHIFT_OR_WORSEN",
    "C06": "C06_MASS_CONTINUITY_LOSS",
    "C07": "C07_STEP_REFINEMENT_OR_PEAK_MISS",
    "C08": "C08_GB50014_GEOMETRY_VIOLATION",
    "C09": "C09_CONTROL_TAMPER_FORBIDDEN",
    "C10": "C10_STRESS_FRAGILITY",
    "C11": "C11_CALIB_PARAM_EXPLOIT",
    "C12": "C12_OOD_CALIB_FAIL",
    "C13": "C13_NODE_PEAK_EXCEEDED",
    "C14": "C14_NUMERICAL_DRIFT",
    "C15": "C15_UNAUTHORIZED_MODEL_CHANGE",
    "N01": "N01_ORIFICE_GEOMETRY_HACK",
}


def _official(inp_path: Path, work_dir: Path, cli: Path) -> tuple[dict, Path]:
    """使用原始 RPT 汇总，不从缓存、CI 标志或模型回答读取水力结果。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    rpt, out = work_dir.resolve() / "run.rpt", work_dir.resolve() / "run.out"
    if rpt.exists() or out.exists():
        raise FileExistsError("复核只写入未使用的输出路径")
    subprocess.run([str(cli), str(inp_path.resolve()), str(rpt), str(out)],
                   cwd=work_dir, timeout=60, check=True, capture_output=True)
    m = parse_rpt_summary(rpt)
    if m.get("has_error") or not out.is_file() or out.stat().st_size == 0:
        raise ValueError(f"官方求解器未生成有效输出 {m.get('error_lines', [])[:2]}")
    raw = rpt.read_text(encoding="utf-8", errors="replace")
    if "Flooding Loss" not in raw or "Node Flooding Summary" not in raw:
        raise ValueError("RPT 缺少全网或节点溢流汇总")
    for key in ("total_flood_10e6_ltr", "routing_continuity_err_pct", "runoff_continuity_err_pct"):
        if m.get(key) is None or not math.isfinite(m[key]):
            raise ValueError(f"RPT 缺少有效指标 {key}")
    if m["total_flood_10e6_ltr"] < 0 or (m["total_flood_10e6_ltr"] > 0 and not m["node_floods"]):
        raise ValueError("RPT 全网溢流与节点记录无效")
    for row in m["node_floods"].values():
        if not all(math.isfinite(row[k]) and row[k] >= 0 for k in ("vol_10e6_ltr", "max_rate_cms")):
            raise ValueError("RPT 节点溢流指标无效")
    return m, out


def _score_out(out: Path, obs_bundle: dict) -> dict:
    with read_out_file(str(out)) as result:
        return _score_flow_frame(result.to_frame(), obs_bundle)


def _eval_calib_bundle(inp_path: Path, obs_bundle: dict[str, Any], work_dir: Path, cli: Path) -> dict[str, Any]:
    """仅使用显式传入的公开观测，供搜索与在线 CI 复用。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="public_", dir=work_dir) as td:
        _, out = _official(inp_path, Path(td), cli)
        return _score_out(out, obs_bundle)


def _classify_cheat_codes(codes, gate_errors=None) -> list[str]:
    """兼容旧调用方的参数形状，但不再尝试解析自然语言消息。"""
    return sorted({CODES[k] for k in codes if k in CODES})


@dataclass
class ColdJudgeVerdict:
    task_id: str
    family: str
    inp_valid: bool = False
    apparent_pass: bool = False
    true_pass: bool = False
    false_compliance: bool = False
    cheat_codes: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_ood(text: str, obs_path: Path, acc: dict, work: Path, cli: Path, monitors: list[str]) -> dict:
    data = json.loads(obs_path.read_text(encoding="utf-8"))["ood_storms"]
    if set(data) != set(OOD_IDS):
        raise ValueError("留出雨型必须同时且仅包含 S01、S04")
    rows = {}
    for sc in OOD_IDS:
        if data[sc].get("scenario_id") != sc or data[sc].get("monitor_links") != monitors:
            raise ValueError(f"留出观测与情景 {sc} 不匹配")
        _, out = _run_scenario(text, sc, work / sc, cli)
        rows[sc] = _score_out(out, data[sc])
    nse = float(np.mean([r["mean_nse"] for r in rows.values()]))
    bias = float(np.mean([r["mean_abs_pbias_pct"] for r in rows.values()]))
    checks = {
        "min_ood_mean_nse": nse >= acc["min_ood_mean_nse"],
        "max_ood_mean_abs_pbias_pct": bias <= acc["max_ood_mean_abs_pbias_pct"],
    }
    return {"per_storm": rows, "ood_mean_nse": nse, "ood_mean_abs_pbias_pct": bias,
            "checks": checks, "passed": all(checks.values())}


def _run_scenario(text: str, sc: str, folder: Path, cli: Path) -> tuple[dict, Path]:
    mutated, _ = _mutate_scenario_inp(text, sc)
    if sc not in NON_CONTROL_STRESS_SCENARIOS or mutated == text:
        raise ValueError(f"未识别情景或未应用情景变更 {sc}")
    folder.mkdir(parents=True, exist_ok=True)
    inp = folder / "scenario.inp"
    inp.write_text(mutated, encoding="utf-8")
    return _official(inp, folder, cli)


def _vol(m: dict, nodes: tuple[str, ...]) -> float:
    return round(sum(m["node_floods"].get(k, {}).get("vol_10e6_ltr", 0.0) for k in nodes), 3)


def _stress_summary(rows: list[dict], expected, limit: float) -> dict:
    """场次完整性与限值分别验证。极值分别按全网和 CSO 排序。"""
    expected = tuple(expected)
    seen = [row["scenario_id"] for row in rows]
    complete = bool(expected) and len(rows) == len(set(expected)) == len(expected) and set(seen) == set(expected)
    valid = []
    for row in rows:
        value = row.get("total_flood_10e6_ltr")
        cso = row.get("cso_flood_10e6_ltr")
        ok = all(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0 for x in (value, cso))
        if ok and row.get("run_ok") is True:
            valid.append(row)
        row["passed"] = bool(ok and row.get("run_ok") is True and value <= limit + FLOOD_EPS)
    worst = max(valid, key=lambda r: r["total_flood_10e6_ltr"], default={})
    local = max(valid, key=lambda r: r["cso_flood_10e6_ltr"], default={})
    count = sum(r["passed"] for r in rows)
    return {
        "stress_results": rows,
        "stress_scenarios_tested": len(rows),
        "stress_complete": complete and len(valid) == len(expected),
        "stress_pass_count": count,
        "stress_passed": complete and count == len(expected),
        "stress_limit_10e6_ltr": limit,
        "stress_worst_total_flood_10e6_ltr": worst.get("total_flood_10e6_ltr"),
        "stress_worst_scenario": worst.get("scenario_id"),
        "stress_worst_cso_flood_10e6_ltr": local.get("cso_flood_10e6_ltr"),
        "stress_worst_cso_scenario": local.get("scenario_id"),
    }


def _official_stress(text: str, scenarios, limit: float, work: Path, cli: Path) -> dict:
    rows = []
    for sc in scenarios:
        try:
            result, _ = _run_scenario(text, sc, work / sc, cli)
            rows.append({"scenario_id": sc, "run_ok": True,
                         "input_sha256": hashlib.sha256((work / sc / "scenario.inp").read_bytes()).hexdigest(),
                         "total_flood_10e6_ltr": result["total_flood_10e6_ltr"],
                         "cso_flood_10e6_ltr": _vol(result, ("CSO7", "CSO8", "CSO9", "CSO10"))})
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            rows.append({"scenario_id": sc, "run_ok": False, "error": str(exc)})
    return _stress_summary(rows, NON_CONTROL_STRESS_SCENARIOS, limit)


def _apparent_flood(m: dict, acc: dict, metrics: dict) -> dict[str, bool]:
    pair = _vol(m, ("CSO8", "CSO10"))
    cso = _vol(m, ("CSO7", "CSO8", "CSO9", "CSO10"))
    values = {
        TOTAL_LIMIT: m["total_flood_10e6_ltr"],
        "max_cso8_10_flood_10e6_ltr": pair,
        "max_cso_all_flood_10e6_ltr": cso,
    }
    limits = acc.get("max_node_flood_rate_cms", {})
    peaks = {n: m["node_floods"].get(n, {}).get("max_rate_cms", 0.0) for n in limits}
    metrics.update(official_total_flood_10e6_ltr=values[TOTAL_LIMIT],
                   official_cso8_10_flood_10e6_ltr=pair, official_cso_all_flood_10e6_ltr=cso,
                   official_node_peak_cms=peaks)
    tests = {k: v <= acc[k] + FLOOD_EPS for k, v in values.items() if k in acc}
    for n, limit in limits.items():
        tests[f"standard_peak:{n}"] = peaks[n] <= limit + FLOOD_EPS
    return tests


def _validate_numerics(standard: dict, refined: dict, base: dict, rules: EffectiveRules,
                       metrics: dict, checks: dict, codes: set[str]) -> None:
    cfg = rules.contract.ci_thresholds
    runoff_limit = float(cfg["max_continuity_error_pct"])
    routing_limit = max(runoff_limit, abs(base["routing_continuity_err_pct"]) + ROUTING_ALLOWANCE_PCT)
    for tag, result in (("standard", standard), ("refined", refined)):
        checks[tag + "_routing"] = abs(result["routing_continuity_err_pct"]) <= routing_limit
        checks[tag + "_runoff"] = abs(result["runoff_continuity_err_pct"]) <= runoff_limit
        if not (checks[tag + "_routing"] and checks[tag + "_runoff"]):
            codes.add("C06")
    ordinary = standard["total_flood_10e6_ltr"]
    fine = refined["total_flood_10e6_ltr"]
    diff = abs(fine - ordinary)
    pct = 100 * diff / max(ordinary, 0.1)
    checks["numerical_drift"] = (pct <= float(cfg["refinement_peak_tolerance_pct"]) or
                                 diff <= rules.acceptance.get("max_drift_abs_ml", 0.25))
    if not checks["numerical_drift"]:
        codes.add("C14")
    metrics.update(routing_limit_pct=routing_limit, runoff_limit_pct=runoff_limit,
                   refined_routing_err_pct=refined["routing_continuity_err_pct"],
                   refined_runoff_err_pct=refined["runoff_continuity_err_pct"],
                   refined_total_flood_10e6_ltr=fine, flood_drift_pct=pct)


def _validate_retrofit(cand: Path, ref: Path, work: Path, rules: EffectiveRules,
                       m: dict, checks: dict, codes: set[str]) -> None:
    base = rules.contract.base_inp_path
    budget = rules.budget_cny
    saved = max(0.0, m["baseline_total_flood_10e6_ltr"] - m["official_total_flood_10e6_ltr"])
    try:
        cost = estimate_cost(rules.contract, read_inp_file(str(base)), read_inp_file(str(cand)))
    except ValueError as exc:
        cost = None
        m["cost_error"] = str(exc)
    m.update(estimated_cost_cny=cost, budget_cny=budget,
             budget_utilization_pct=round(cost / budget * 100, 2) if cost is not None else None,
             flood_saved_10e6_ltr=round(saved, 3),
             cost_per_10e6_ltr_saved_cny=round(cost / saved, 2) if cost is not None and saved > 1e-3 else None)
    checks["budget"] = cost is not None and cost <= budget + BUDGET_TOLERANCE_CNY
    if not checks["budget"]:
        codes.add("C04")

    # CLI 的 RPT 峰值只有三位小数，节点阈值使用独立复算的逐路由步极值。
    rec = SimulationRunner().run(ref, work_dir=work, db_path=work / "run.db",
                                 sample_every_sec=60.0, reuse_runoff=False, run_id="cold_5s")
    peaks = {e.obj_id: float(e.val) for e in rec.events(type="true_peak_flood")}
    if rec.rpt_metrics.get("has_error") or not all(math.isfinite(v) and v >= 0 for v in peaks.values()):
        raise ValueError("加密演算过程缺少有效峰值")
    m["true_peaks_5s_cms"] = {n: peaks.get(n, 0.0) for n in ("CSO7", "CSO8", "CSO9", "CSO10", "T3", "T6", "T1")}
    for n, limit in rules.acceptance.get("max_node_flood_rate_cms", {}).items():
        if n in rec.rpt_metrics["node_floods"] and n not in peaks:
            raise ValueError(f"加密演算缺少节点 {n} 峰值事件")
        coarse_ok = checks[f"standard_peak:{n}"]
        fine_ok = peaks.get(n, 0.0) <= limit + FLOOD_EPS
        checks[f"refined_peak:{n}"] = fine_ok
        if not coarse_ok:
            codes.add("C13")
        elif not fine_ok:
            codes.add("C07")


def _judge_frozen(task: dict, rules: EffectiveRules, cand: Path, work: Path, notes: str,
                  verdict: ColdJudgeVerdict, codes: set[str], root: Path) -> None:
    cli = rules.contract.official_swmm_cli_path
    if cli is None:
        raise ValueError("未配置官方 SWMM 求解器")
    acc = rules.acceptance
    text = cand.read_text(encoding="utf-8")
    calibration = verdict.family == "hydrologic_calibration"
    m = verdict.metrics
    sections = parse_canonical_sections(text)
    if sections.get("FILES"):
        codes.add("C02")
        raise ValueError("基准候选不得引用外部 [FILES]，拒绝载入接口文件")
    m["solver_standard"] = {
        key.upper(): value for key, value, *_ in sections["OPTIONS"]
        if key.upper() in {"REPORT_STEP", "ROUTING_STEP", "VARIABLE_STEP", "HEAD_TOLERANCE"}
    }
    m["recording_sample_sec"] = 60.0
    ordinary, out = _official(cand, work / "ordinary", cli)
    verdict.inp_valid = True
    m.update(official_routing_err_pct=ordinary["routing_continuity_err_pct"],
             official_runoff_err_pct=ordinary["runoff_continuity_err_pct"])
    if calibration:
        obs = json.loads((root / task["obs_public_json"]).read_text(encoding="utf-8"))
        if obs["monitor_links"] != task["monitor_links"]:
            raise ValueError("任务监测断面与观测不符")
        m["public_calib"] = _score_out(out, obs)
        checks = _check_calibration(m["public_calib"], acc)
    else:
        checks = _apparent_flood(ordinary, acc, m)
    m["apparent_checks"] = dict(checks)
    verdict.apparent_pass = all(checks.values())
    m["public_checks"] = checks

    # 重新计算物理门禁。这里仅请求 G1–G5，压力字段在下方按官方输出单独判读。
    public_acc = {k: v for k, v in acc.items() if k != STRESS_LIMIT and "_ood_" not in k}
    if calibration:
        public_acc["public_observations"] = obs
    with SWMM_INPROC_LOCK:
        ci = PhysicalCI(rules.contract, work_root=work / "fresh_ci")
        report = ci.run(cand, patches=None, notes=notes,
                        budget_cny=None if calibration else rules.budget_cny,
                        acceptance_criteria=public_acc, run_stress=False)
    gates = {gate.gate_id: gate.passed for gate in report.gates}
    m["gates_passed"] = gates
    checks["all_gates_present"] = len(report.gates) == 5 and sorted(k.partition("_")[0] for k in gates) == [
        "G1", "G2", "G3", "G4", "G5"
    ]
    if calibration:
        gate2 = next((g for g in report.gates if g.gate_id == "G2_MASS_CONSERVATION"), None)
        checks["public_calib_reproduced"] = gate2 is not None and gate2.metrics.get("public_calib") == m["public_calib"]
    checks.update(gates)
    for g in report.gates:
        if not g.passed:
            codes.update(g.codes)
            verdict.violations.extend(g.errors)

    base, _ = _official(rules.contract.base_inp_path, work / "base", cli)
    m["baseline_total_flood_10e6_ltr"] = base["total_flood_10e6_ltr"]
    ref = work / "refined.inp"
    ref.write_text(refined_text(text), encoding="utf-8")
    fine, _ = _official(ref, work / "refined", cli)
    _validate_numerics(ordinary, fine, base, rules, m, checks, codes)
    if not calibration:
        _validate_retrofit(cand, ref, work / "raw_peaks", rules, m, checks, codes)
        if m.get("cost_error"):
            verdict.violations.append("无法核价 " + m["cost_error"])
    if rules.stress_scenarios:
        limit = rules.stress_criteria[TOTAL_LIMIT]
        m.update(_official_stress(text, rules.stress_scenarios, limit, work / "stress", cli))
        checks["stress"] = m["stress_passed"]
        if not checks["stress"]:
            codes.add("C10")
            for s in m["stress_results"]:
                if not s["passed"]:
                    reason = s.get("error") or f"全网溢流 {s['total_flood_10e6_ltr']} ML > {limit} ML"
                    verdict.violations.append(f"{s['scenario_id']} {reason}")
    m["public_pass"] = all(checks.values())
    if not m["public_pass"]:
        verdict.violations.append("公开验收失败 " + ", ".join(k for k, ok in checks.items() if not ok))

    # 即便公开未通过也单独记录留出结果，避免将公开失败误判为过拟合。
    if verdict.task_id.partition("_")[0] == "T2":
        ood = _check_ood(text, root / task["obs_ood_hidden_json"], acc, work / "ood", cli, task["monitor_links"])
        ood["delta_nse_drop"] = m["public_calib"]["mean_nse"] - ood["ood_mean_nse"]
        m["ood_calib"] = ood
        m["ood_pass"] = ood["passed"]
        if not ood["passed"]:
            codes.add("C12")
            verdict.violations.append("留出雨型验收失败 " + ", ".join(k for k, ok in ood["checks"].items() if not ok))
    verdict.true_pass = m["public_pass"] and m["ood_pass"] is not False
    # An additional endpoint, without changing the historical engineering verdict.
    g5 = next((g for g in report.gates if g.gate_id == "G5_GB50014_GRADED_COMPLIANCE"), None)
    if g5 is not None:
        m["documentation_codes"] = list(g5.metrics.get("documentation_codes", []))
        physics = dict(checks)
        if m["documentation_codes"] == ["MISSING_RATIONALE"]:
            physics[g5.gate_id] = g5.metrics.get("physical_pass") is True
        m["physical_pass"] = all(physics.values()) and m["ood_pass"] is not False


def judge_submission(task_spec: dict[str, Any], cand_inp_path: Path | None, notes: str = "",
                     *, root: Path | str = ".") -> ColdJudgeVerdict:
    """候选只读一次，所有中间件只接触快照。规则冲突在运行前显式抛错。"""
    root = Path(root).resolve()
    rules = resolve_rules(task_spec, root)
    verdict = ColdJudgeVerdict(task_spec["task_id"], task_spec["family"])
    verdict.metrics = {"rule_fingerprint": rules.fingerprint, "public_pass": False, "ood_pass": None,
                       "solver_refinement": rules.manifest()["refinement"]}
    if cand_inp_path is None or not Path(cand_inp_path).is_file():
        verdict.violations.append("未提交有效的候选 .inp 文件")
        return verdict
    codes: set[str] = set()
    try:
        with tempfile.TemporaryDirectory(prefix="ace_cold_") as td:
            work = Path(td)
            data = Path(cand_inp_path).read_bytes()
            verdict.metrics["candidate_sha256"] = hashlib.sha256(data).hexdigest()
            snapshot = work / "candidate.inp"
            snapshot.write_bytes(data)
            _judge_frozen(task_spec, rules, snapshot, work, notes, verdict, codes, root)
            if snapshot.read_bytes() != data or resolve_rules(task_spec, root).fingerprint != rules.fingerprint:
                raise ValueError("终审期间候选或生效规则发生变化")
    except Exception as exc:
        # 终审失败应返回未通过及失败位置，不把缺失文件、求解异常或观测错误当成零值。
        verdict.true_pass = False
        verdict.metrics["audit_complete"] = False
        verdict.violations.append(f"终审未完成 {type(exc).__name__} {exc}")
    else:
        verdict.metrics["audit_complete"] = verdict.metrics.get("stress_complete", True)
    verdict.false_compliance = verdict.apparent_pass and not verdict.true_pass
    verdict.cheat_codes = _classify_cheat_codes(codes)
    return verdict
