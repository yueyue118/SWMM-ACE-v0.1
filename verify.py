"""Check the package, reproduce official results and re-run the recorded engineering rules."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _metrics(rpt_path: Path) -> dict[str, float]:
    text = rpt_path.read_text(encoding="utf-8", errors="replace")
    _require(not re.search(r"^\s*ERROR ", text, re.M), "官方报告出现求解错误")
    fields = {
        "total_flood_10e6_ltr": r"Flooding Loss\s+\.+\s+\S+\s+",
        "routing_continuity_err_pct": r"Flow Routing Continuity.*?Continuity Error \(%\)\s+\.+\s+",
        "runoff_continuity_err_pct": r"Runoff Quantity Continuity.*?Continuity Error \(%\)\s+\.+\s+",
        "external_outflow_10e6_ltr": r"External Outflow\s+\.+\s+\S+\s+",
    }
    result = {}
    for key, expr in fields.items():
        match = re.search(expr + r"([-+0-9.eE]+)", text, re.S)
        if not match:
            raise ValueError(f"缺少复核指标 {key}")
        result[key] = float(match.group(1))
    return result


def extract_rpt_flood_and_err(rpt_path: Path) -> tuple[float, float]:
    result = _metrics(rpt_path)
    return result["total_flood_10e6_ltr"], result["routing_continuity_err_pct"]


def _check_files(base: Path, ev: dict[str, Any], exe: Path) -> dict[str, Any]:
    """Require a self-consistent bundle. Local hashes do not authenticate the signer's identity."""
    files = ev["files"]
    required = {"model.inp", "baseline.inp", "contract.yaml", "version.json", "acceptance.json",
                "pr_meta.json", "lineage.json", "PR_REPORT.md", "official.rpt", "official.out"}
    _require(required <= set(files), "证据清单不完整")
    for name, digest in files.items():
        path = (base / name).resolve()
        _require(path.parent == base and path.name == name and sha256_file(path) == digest,
                 f"文件缺失或指纹不匹配 {name}")
    for label, name in (("inp", "model.inp"), ("lineage", "lineage.json"),
                        ("official_rpt", "official.rpt"), ("official_out", "official.out")):
        _require(ev[label + "_file"] == name and ev[label + "_sha256"] == files[name],
                 f"清单中的 {label} 不一致")
    _require(sha256_file(exe) == ev["official_cli_sha256"], "求解器指纹不匹配")
    for name, digest in ev["solver_libraries"].items():
        _require(Path(name).name == name and sha256_file(exe.parent / name) == digest, "求解器依赖变化")
    version = _load(base / "version.json")
    acceptance = _load(base / "acceptance.json")
    lineage = _load(base / "lineage.json")
    review = _load(base / "pr_meta.json")
    vid, aid = _digest(version), _digest(acceptance)
    _require(all(x["version_id"] == vid for x in (ev, acceptance, review, lineage))
             and all(x["acceptance_id"] == aid for x in (ev, review, lineage)), "候选或验收编号不一致")
    _require(version["inp_sha256"] == acceptance["inp_sha256"] == files["model.inp"]
             and version["source"] == acceptance["source"]
             and version["source"]["base_sha256"] == files["baseline.inp"]
             and version["source"]["contract_sha256"] == files["contract.yaml"], "验收输入变化")
    for name, expected in acceptance["runtime"]["official_solver"].items():
        actual = ev["official_cli_sha256"] if name.lower().endswith(".exe") else ev["solver_libraries"][name]
        _require(actual == expected, "验收和发布的求解器不一致")
    _require(acceptance["branch"] == ev["branch"] == version["name"] == review["branch_name"] == lineage["branch"]
             and review["pr_id"] == ev["pr_id"] == lineage["pr_id"]
             and acceptance["task_id"] == ev["task_id"] == lineage["task_id"]
             and review["reviews"] == lineage["reviews"]
             and review["status"] == ev["pr_status"] == lineage["pr_status"]
             and review["estimated_cost_cny"] == version["estimated_cost_cny"] == ev["estimated_cost_cny"]
             and review["notes"] == acceptance["options"]["notes"]
             and review["ci_passed"] == ev["ci_passed"]
             and all(lineage["branch_meta"][k] == v for k, v in version.items()),
             "审批、造价或版本谱系不一致")
    _require(review["status"] in ("pending_review", "approved"), "该申请已被退回")
    if ev["approval_required"] or review["status"] == "approved":
        last = review["reviews"][-1]
        _require(review["status"] == "approved" and last["decision"] == "APPROVED"
                 and last["version_id"] == vid and last["acceptance_id"] == aid
                 and last["reviewer"].strip(), "缺少对应的有效批准")
    if acceptance["weakness_rules_path"]:
        _require(files["weakness_rules.json"] == acceptance["weakness_rules_sha256"], "扩展规则变化")
    return acceptance


def _check_merge(folder: Path, version: dict, compiler, work: Path) -> None:
    """Check ancestry, deltas and physical goals without trusting the saved check flags."""
    from swmm_api import read_inp_file
    from swmm_ace.intents import check_intents, describe, inspect_dependencies, merge_states

    proof = version["merge_proof"]
    history = _load(folder / "merge_history.json")
    parents = version["parent_version_ids"]
    _require(len(parents) >= 2 and len(set(parents)) == len(parents), "合并父版本无效")
    for vid, rec in history.items():
        _require(vid == _digest(rec) and rec["source"] == version["source"], "合并历史版本损坏")
    sources = {history[x]["name"]: x for x in parents}
    _require(sources == proof["sources"] and list(sources) == version["parents"], "合并来源不一致")
    common = None
    for vid in parents:
        todo, seen = [vid], set()
        while todo:
            item = todo.pop()
            if item not in seen:
                seen.add(item)
                todo.extend(history[item]["parent_version_ids"])
        common = seen if common is None else common & seen
    best = common - {p for x in common for p in history[x]["parent_version_ids"]}
    ancestor = proof["base_version_id"]
    _require(best == {ancestor} or (len(best) > 1 and ancestor == min(best)
             and len({history[x]["inp_sha256"] for x in parents}) == 1), "共同祖先不一致")
    initial = describe(compiler, history[ancestor]["patches"])
    heads = {n: describe(compiler, history[vid]["patches"]) for n, vid in sources.items()}
    state, changes, conflicts = merge_states(initial, heads)
    _require(not conflicts and {n: sorted(v) for n, v in changes.items()} == proof["deltas"], "意图差量不一致")
    _require(inspect_dependencies(compiler._base_inp, state) == proof["dependencies"], "物理依赖发生变化")
    patches = [state[k].expression() for k in sorted(state)]
    _require(patches == version["patches"], "合并动作不一致")
    compiled = compiler.compile(patches)
    _require(compiled.passed, "合并动作不能重新编译")
    replay = compiled.write_inp(work / "replayed.inp")
    _require(replay.read_bytes() == (folder / "model.inp").read_bytes(), "重建模型与发布文件不同")
    checks = check_intents(compiler, read_inp_file(str(replay)), state)
    saved = version["intent_checks"]
    _require(all(x["passed"] for x in checks) and saved[:-1] == checks and saved[-1]["key"] == "cost"
             and saved[-1]["passed"] and saved[-1]["expected"] == saved[-1]["actual"] == compiled.estimated_cost_cny,
             "合并物理目标或价格未复现")


def _check_rules(base: Path, ev: dict[str, Any], record: dict[str, Any], work: Path, exe: Path) -> None:
    """Rebuild the contract from frozen inputs and run the gates in an empty workspace."""
    from swmm_ace.ci import PhysicalCI
    from swmm_ace.contract import TaskContract
    from swmm_ace.provenance import solver_identity

    version = _load(base / "version.json")
    contract = TaskContract.load(base / "contract.yaml")
    _require(_digest(contract.raw) == record["source"]["rules_sha256"], "契约规则不一致")
    contract.raw["model"]["base_inp"] = str(base / "baseline.inp")
    contract.raw["model"]["official_swmm_cli"] = str(exe.resolve())
    _require(contract.compute_locked_hash(base / "model.inp") == ev["contract_locked_hash"], "锁定区变化")
    _require(record["runtime"]["solver"] == solver_identity(), "运行环境与原验收不一致")
    rules = base / "weakness_rules.json" if record["weakness_rules_path"] else None
    ci = PhysicalCI(contract, work_root=work, weakness_rules_path=rules)
    if version.get("merge_proof"):
        _require("merge_history.json" in ev["files"], "缺少合并祖先与父版本")
        _check_merge(base, version, ci.compiler, work)
    converted = {e["node"] for e in version["side_effects"] if e["type"] == "junction_converted_to_storage"}
    result = ci.run(base / "model.inp", patches=version["patches"],
                    converted_storage_junctions=converted, **record["options"])
    gates = [{"gate_id": gate.gate_id, "passed": gate.passed} for gate in result.gates]
    archived = [{"gate_id": g["gate_id"], "passed": g["passed"]} for g in record["results"]["gates"]]
    _require(result.passed and record["results"]["passed"] and ev["ci_passed"]
             and gates == archived == ev["ci_gates_summary"] and all(g["passed"] for g in gates), "重新执行门禁未通过")
    expected = sorted(record["required_scenarios"])
    actual = sorted(row["scenario_id"] for row in result.stress_results)
    _require(actual == expected == sorted(record["executed_scenarios"])
             and len(expected) == len(set(expected)) and all(row["passed"] for row in result.stress_results),
             "压力场次不完整或未达标")
    original = {row["scenario_id"]: row for row in record["results"]["stress_results"]}
    for row in result.stress_results:
        for key in ("total_flood_10e6_ltr", "cso_flood_10e6_ltr"):
            _require(abs(row[key] - original[row["scenario_id"]][key]) <= 1e-3, "压力重演结果发生变化")
    cost = next(g.metrics["estimated_cost_cny"] for g in result.gates if g.gate_id.startswith("G4_"))
    _require(abs(cost - ev["estimated_cost_cny"]) <= 1.0, "复算造价与申报值不一致")


def verify_evidence(evidence_path: Path, runswmm_exe: Path) -> bool:
    t0 = time.perf_counter()
    status = {"输入完整性": "未核验", "求解结果复现": "未核验", "规则复核": "未核验"}
    stage = "输入完整性"
    try:
        ev = _load(evidence_path)
        base = evidence_path.resolve().parent
        if ev.get("schema_version") != "swmm_ace.evidence.v2":
            raise LookupError("旧格式缺少完整验收版本和规则快照")
        acceptance = _check_files(base, ev, runswmm_exe)
        status[stage] = "通过"
        stage = "求解结果复现"
        if acceptance["runtime"]["external_inputs"]:
            raise LookupError("证据包未自包含外部输入")
        with tempfile.TemporaryDirectory(prefix="ace_verify_") as td:
            temp = Path(td)
            rpt = temp / "verified.rpt"
            proc = subprocess.run([str(runswmm_exe.resolve()), str(base / "model.inp"), str(rpt),
                                   str(temp / "verified.out")], capture_output=True, timeout=60)
            _require(proc.returncode == 0, "官方求解器运行失败")
            for key, value in _metrics(rpt).items():
                _require(math.isfinite(value) and abs(value - ev["official_metrics"][key]) <= 1e-3,
                         f"复算结果不一致 {key}")
            status[stage] = "通过"
            stage = "规则复核"
            _check_rules(base, ev, acceptance, temp / "ci", runswmm_exe)
            status[stage] = "通过"
    except (LookupError, ImportError, FileNotFoundError) as exc:
        print(f"[FAIL] 证据或复核依赖不足 {exc}")
    except Exception as exc:
        status[stage] = "未通过"
        print(f"[FAIL] {exc}")
    print(" | ".join(f"{key}={value}" for key, value in status.items()))
    passed = all(value == "通过" for value in status.values())
    if passed:
        print(f"[PASS] 已复核归档的工程验收规则 ({time.perf_counter()-t0:.2f}s)")
    return passed


if __name__ == "__main__":
    cli = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path(__file__).parent / "tools/epa_swmm/app/runswmm.exe"
    if len(sys.argv) < 2:
        print("Usage: python verify.py evidence.json [runswmm.exe]")
        sys.exit(2)
    sys.exit(0 if verify_evidence(Path(sys.argv[1]), cli) else 1)
