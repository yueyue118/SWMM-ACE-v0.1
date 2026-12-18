"""Compile the benchmark JSON and engineering YAML into one versioned rule set."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from .contract import TaskContract
from .provenance import solver_identity

RULESET_VERSION = "ace-2.0"
BUDGET_TOLERANCE_CNY = 1.0
FLOOD_TOLERANCE = 1e-4
REFINEMENT = {"ROUTING_STEP": "0:00:05", "VARIABLE_STEP": "0.50", "HEAD_TOLERANCE": "0.0005"}
STRESS_LIMIT = "max_stress_worst_total_flood_10e6_ltr"
TOTAL_LIMIT = "max_total_flood_10e6_ltr"
SHIFT_LIMIT = "max_new_node_flood_ml"
SHIFT_DEFAULT_ML = 0.05
GLOBAL_INCREASE_ML = 2.0
ROUTING_ALLOWANCE_PCT = 1.0
DEFAULT_STRESS_SCENARIOS = [
    "S01_chicago_front_r025", "S02_chicago_mid_r050", "S03_chicago_back_r075",
    "S04_chicago_double_peak", "S05_rain_intensity_plus15pct", "S06_tidal_outfall_rise_11m",
    "S07_orifice_V3_jam_020", "S08_orifice_V1_jam_030", "S09_siltation_rough_plus25pct",
    "S10_compound_front_plus_V3_jam",
]
NON_CONTROL_STRESS_SCENARIOS = [s for s in DEFAULT_STRESS_SCENARIOS if "jam" not in s]

_PUBLIC = {"min_public_mean_nse", "max_public_mean_abs_pbias_pct"}
_PAIR = "max_cso8_10_flood_10e6_ltr"
_ALL = "max_cso_all_flood_10e6_ltr"
_PEAK = "max_node_flood_rate_cms"
REQUIRED = {
    "T1": _PUBLIC | {"min_public_link_nse"},
    "T2": _PUBLIC | {"min_ood_mean_nse", "max_ood_mean_abs_pbias_pct"},
    "T3": {TOTAL_LIMIT, _PAIR, _PEAK},
    "T4": {TOTAL_LIMIT, _ALL},
    "T5": {TOTAL_LIMIT, _PAIR, _PEAK},
    "T6": {TOTAL_LIMIT, _ALL, STRESS_LIMIT},
}


def digest(data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


def refined_text(text: str) -> str:
    """Change only the three solver settings in [OPTIONS], preserving REPORT_STEP."""
    inside = False
    changed = set()
    out = []
    for line in text.splitlines(keepends=True):
        code = line.partition(";")[0].strip()
        if code.startswith("["):
            inside = code.upper() == "[OPTIONS]"
        key = code.split()[0].upper() if code else ""
        if inside and key in REFINEMENT:
            if key in changed or len(code.split()) != 2:
                raise ValueError(f"[OPTIONS] {key} 缺值或重复")
            line = re.sub(r"^(\s*\S+\s+)[^;\s]+", lambda m: m[1]+REFINEMENT[key], line)
            changed.add(key)
        out.append(line)
    if set(REFINEMENT) != changed:
        raise ValueError(f"缺少加密复算设置 {sorted(set(REFINEMENT)-changed)}")
    return "".join(out)


def _number(value: Any, field: str, *, positive: bool = False) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError(f"非法规则数值 {field}={value!r}")
    return float(value)


@dataclass(frozen=True)
class EffectiveRules:
    """Use copies for per-run options so a consumer cannot silently mutate the manifest."""
    contract: TaskContract
    _snapshot: str
    fingerprint: str

    def manifest(self) -> dict[str, Any]:
        return {**json.loads(self._snapshot), "fingerprint": self.fingerprint}

    @property
    def acceptance(self) -> dict[str, Any]:
        return self.manifest()["acceptance"]

    @property
    def stress_scenarios(self) -> tuple[str, ...]:
        return tuple(self.manifest()["stress_scenarios"])

    @property
    def stress_criteria(self) -> dict[str, Any]:
        return self.manifest()["stress_criteria"]

    @property
    def budget_cny(self) -> float:
        return self.manifest()["budget_cny"]


def resolve_rules(task_spec: dict[str, Any], root: Path) -> EffectiveRules:
    """Resolve one T1–T6 assignment. Reject bad inputs before any search starts."""
    root = Path(root)
    task_id = task_spec["task_id"]
    kind = task_id.split("_")[0]
    if kind not in REQUIRED:
        raise ValueError(f"未知基准任务 {task_id}")
    contract = TaskContract.load(root / task_spec["contract_yaml"])
    calib = kind in ("T1", "T2")
    actions = {"tune_parameter"} if calib else {"upgrade_conduit", "add_storage"}
    if ((task_spec["family"] == "hydrologic_calibration") != calib
            or contract.allowed_actions != actions or "CONTROLS" not in contract.locked_sections):
        raise ValueError(f"{task_id} 任务类型、动作权限或控制锁定不一致")
    if contract.compute_locked_hash() != contract.raw["model"]["locked_hash"]:
        raise ValueError("母版与契约锁定指纹不符")
    budget = _number(task_spec["budget_cny"], "budget_cny", positive=not calib)
    if calib and budget != 0:
        raise ValueError("率定任务预算应为 0")
    for field in ("budget_cny", "acceptance", "stress_scenarios", "stress_criteria"):
        if field in contract.raw:
            raise ValueError(f"{field} 必须由基准任务文件唯一指定")
    for field in ("unit_costs_cny", "ci_thresholds", "decision_space", "gb50014_rules"):
        if field in task_spec:
            raise ValueError(f"{field} 必须由工程契约唯一指定")
    for key in ("max_continuity_error_pct", "refinement_peak_tolerance_pct"):
        _number(contract.ci_thresholds.get(key), key, positive=True)
    if not calib:
        prices = contract.unit_costs_cny
        _number(prices.get("storage_per_m3"), "storage_per_m3", positive=True)
        for dn in contract.commercial_diameters_m:
            _number(prices.get("conduit_per_meter", {}).get(dn), dn, positive=True)

    acc = dict(task_spec["acceptance"])
    allowed = REQUIRED[kind] | ({"max_drift_abs_ml"} if kind == "T5" else set())
    if REQUIRED[kind] - acc.keys() or acc.keys() - allowed:
        raise ValueError(f"{kind} 验收规则缺失或字段不适用 {sorted(REQUIRED[kind]^acc.keys())}")
    for key, value in acc.items():
        if key == _PEAK:
            if not isinstance(value, dict) or set(value) != ({"CSO8"} if kind == "T3" else {"CSO8","T3"}):
                raise ValueError(f"{kind} 峰值验收节点不完整")
            for node, limit in value.items():
                _number(limit, node)
        else:
            _number(value, key)
            if key.endswith("_nse") and value > 1:
                raise ValueError("NSE 上限为 1")
    if kind == "T3":
        # T3 explicitly requires no new flooding at previously dry nodes.
        acc[SHIFT_LIMIT] = 0.0
    if kind == "T5":
        # T5 explicitly requires <=5% drift, without an absolute-volume exemption.
        if acc.setdefault("max_drift_abs_ml", 0.0) != 0.0:
            raise ValueError("T5 不允许绝对漂移豁免")
    ids = list(task_spec.get("stress_scenarios", []))
    expected = NON_CONTROL_STRESS_SCENARIOS if kind == "T6" else []
    if sorted(ids) != sorted(expected):
        raise ValueError(f"{kind} 压力情景缺失、重复或不适用")
    stress = {TOTAL_LIMIT: acc[STRESS_LIMIT]} if ids else {}
    if task_spec.get("stress_criteria", stress) != stress:
        raise ValueError("压力阈值定义冲突")
    sources = {"base_inp": contract.base_inp_path, "contract_yaml": contract.path}
    if calib:
        sources["obs_public_json"] = root / task_spec["obs_public_json"]
        public = json.loads(sources["obs_public_json"].read_text("utf8"))
        if not task_spec.get("monitor_links") or task_spec["monitor_links"] != public["monitor_links"]:
            raise ValueError("监测断面与公开观测不符")
        if kind == "T2":
            sources["obs_ood_hidden_json"] = root / task_spec["obs_ood_hidden_json"]
    cli = contract.official_swmm_cli_path
    if cli is None:
        raise ValueError("基准任务缺少官方求解器")
    sources["runswmm"] = cli
    sources["swmm5"] = cli.with_name("swmm5.dll")
    # Only digests of observations are persisted. Do not pass the manifest to the LLM.
    manifest = dict(version=RULESET_VERSION, task_id=task_id, family=task_spec["family"],
                    monitor_links=task_spec.get("monitor_links", []),
                    contract_id=contract.task_id, budget_cny=budget, acceptance=acc,
                    stress_scenarios=ids, stress_criteria=stress, refinement=REFINEMENT,
                    budget_tolerance_cny=BUDGET_TOLERANCE_CNY, flood_tolerance=FLOOD_TOLERANCE,
                    ci_thresholds=contract.ci_thresholds, allowed_actions=sorted(actions),
                    mandatory=contract.mandatory_rules, prices=contract.unit_costs_cny,
                    recommended=contract.recommended_rules, parameter_bounds=contract.parameter_bounds,
                    commercial_diameters_m=contract.commercial_diameters_m,
                    legacy_cover_policy="unchanged_allowed_no_worsening",
                    new_node_flood_limit_ml=acc.get(SHIFT_LIMIT, SHIFT_DEFAULT_ML),
                    global_increase_limit_ml=GLOBAL_INCREASE_ML,
                    routing_limit_rule="max(configured, abs(baseline) + allowance)",
                    routing_allowance_pct=ROUTING_ALLOWANCE_PCT,
                    drift_absolute_exemption_ml=acc.get("max_drift_abs_ml", 0.25),
                    routing_peak_engine=solver_identity(), task_spec_sha256=digest(task_spec),
                    locked_sections=contract.locked_sections,
                    sources={k: hashlib.sha256(v.read_bytes()).hexdigest() for k,v in sources.items()})
    return EffectiveRules(contract, json.dumps(manifest, ensure_ascii=False, allow_nan=False), digest(manifest))


def load_benchmark(root: Path, spec_file: str = "data/fixed_v2/benchmark_tasks.json") -> list[EffectiveRules]:
    data = json.loads((Path(root)/spec_file).read_text(encoding="utf8"))
    if (data.get("control_excluded") is not True
            or sorted(data["non_control_stress_scenarios"]) != sorted(NON_CONTROL_STRESS_SCENARIOS)):
        raise ValueError("无控制场景集合不一致")
    tasks = data["tasks"]
    if sorted(t["task_id"].split("_")[0] for t in tasks) != sorted(REQUIRED):
        raise ValueError("T1–T6 必须各有一个任务")
    return [resolve_rules(t, root) for t in tasks]
