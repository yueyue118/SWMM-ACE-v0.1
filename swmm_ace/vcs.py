"""部件 3：轻量水力 Git (vcs.py) — branch / diff / merge 及 1+1 水力交互效应评估."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any
from uuid import uuid4

from swmm_api import read_inp_file

from .branch_diff import DiffReport, NodeHydraulicDiff as NodeHydraulicDiff, compare_branches
from .compiler import CompileReport, Patch, PatchCompiler, parse_patch
from .contract import TaskContract
from .costing import estimate_cost, storage_volume_m3
from .intents import check_intents, describe, inspect_dependencies, issue, merge_states
from .process_pool import _can_use_process_pool, _get_warm_pool, _shutdown_warm_pool as _shutdown_warm_pool
from .provenance import atomic_write, ci_results, digest_json, external_inputs, sha256_file, solver_identity, write_json
from .runner import RunRecording, SimulationRunner


def _parallel_branch_run_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Execute with a versioned input and a cache namespace for the external data."""
    runner = SimulationRunner(cache_dir=job["cache_dir"])
    rec = runner.run(inp_path=job["inp_path"], db_path=job["db_path"],
                     run_id="vcs_" + job["cache_key"], **job["run_options"])
    return {
        "version_id": job["version_id"], "run_id": rec.run_id,
        "cache_key": job["cache_key"], "run_options": job["run_options"],
        "runtime": job["runtime"], "db_sha256": sha256_file(rec.db_path),
        "runoff_cache_file": str(rec.runoff_cache_file) if rec.runoff_cache_file else None,
        "steps": rec.steps,
        "duration_sec": rec.duration_sec,
        "elapsed_ms": rec.elapsed_ms,
        "sqlite_write_ms": rec.sqlite_write_ms,
        "used_runoff_cache": rec.used_runoff_cache,
        "saved_runoff_cache": rec.saved_runoff_cache,
        "runoff_cache_bypass_reason": rec.runoff_cache_bypass_reason,
        "rpt_metrics": rec.rpt_metrics,
        "top_floods": rec.top_flooding_nodes(limit=20),
        "events_flood_onset": [e.to_dict() for e in rec.events(type="first_flooding")],
        "events_peak_flood": [e.to_dict() for e in rec.events(type="true_peak_flood")],
    }


def _map_branch_jobs(jobs: list[dict[str, Any]]):
    """Keep the same worker and dispatch policy for ordinary and staged recordings."""
    if len(jobs) > 1 and _can_use_process_pool():
        return _get_warm_pool().map(_parallel_branch_run_worker, jobs)
    return map(_parallel_branch_run_worker, jobs)


@dataclass
class MergeResult:
    """多分支合并编译、并发重算与 1+1 水力交互效应分析结果."""

    merged_branch: "Branch | None"
    source_branches: list[str]
    passed: bool
    conflicts: list[str] = field(default_factory=list)
    base_version_id: str = ""
    conflict_details: list[dict[str, Any]] = field(default_factory=list)
    intent_checks: list[dict[str, Any]] = field(default_factory=list)
    dependencies: list[dict[str, Any]] = field(default_factory=list)
    interaction_reason: str = ""
    compile_errors: list[str] = field(default_factory=list)
    compile_warnings: list[str] = field(default_factory=list)
    estimated_cost_cny: float = 0.0
    base_flood_10e6_ltr: float = 0.0
    branch_flood_reductions: dict[str, float] = field(default_factory=dict)
    additive_expected_reduction_10e6_ltr: float = 0.0
    merged_actual_reduction_10e6_ltr: float = 0.0
    interaction_delta_10e6_ltr: float = 0.0
    interaction_ratio: float | None = None
    interaction: str = "unknown"  # 互相加强 / 独立叠加 / 互相替代 / 互相抵消 / 合并冲突
    node_interactions: list[dict[str, Any]] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def summary_text(self) -> str:
        if not self.passed:
            return (
                f"=== Merge Failed ({' + '.join(self.source_branches)}) ===\n"
                f"冲突: {self.conflicts}\n编译错误: {self.compile_errors}"
            )
        lines = [
            f"=== Merge Report: {' + '.join(self.source_branches)} -> {self.merged_branch.name if self.merged_branch else '?'} ===",
            f"总造价: {self.estimated_cost_cny:,.0f} 元 | 合并交互效应: 【{self.interaction}】",
            f"基准全网溢流: {self.base_flood_10e6_ltr:.3f} ×10^6 L",
        ]
        if self.interaction == "不适用":
            lines.append(self.interaction_reason)
            return "\n".join(lines)
        for bname, red in self.branch_flood_reductions.items():
            lines.append(f"  - 单分支 {bname} 独立削减溢流: {red:+.3f} ×10^6 L")
        ratio_s = f"{self.interaction_ratio:.3f}" if self.interaction_ratio is not None else "N/A"
        lines.append(
            f"  - 1+1 理论线性叠加预期: {self.additive_expected_reduction_10e6_ltr:+.3f} ×10^6 L | "
            f"合并实测削减: {self.merged_actual_reduction_10e6_ltr:+.3f} ×10^6 L "
            f"(交互差值 {self.interaction_delta_10e6_ltr:+.3f} ×10^6 L, 效应比={ratio_s})"
        )
        return "\n".join(lines)


class Branch:
    """轻量水力 Git 分支句柄（支持链式 .apply(...)、.run(...)、.diff(...)）."""

    def __init__(self, vcs: "HydraulicVCS", name: str) -> None:
        self._vcs = vcs
        self.name = name

    @property
    def meta(self) -> dict[str, Any]:
        return self._vcs._get_branch_meta(self.name)

    @property
    def version_id(self) -> str:
        return self._vcs.version_id(self.name)

    @property
    def dir(self) -> Path:
        return self._vcs.branches_dir / self.name

    @property
    def inp_path(self) -> Path:
        return self.dir / "model.inp"

    @property
    def db_path(self) -> Path:
        return self.dir / "run.db"

    @property
    def patches(self) -> list[str]:
        return list(self.meta.get("patches", []))

    @property
    def estimated_cost_cny(self) -> float:
        return float(self.meta.get("estimated_cost_cny", 0.0))

    @property
    def compile_report(self) -> CompileReport | None:
        return self._vcs._last_compile_reports.get(self.name)

    def apply(self, patch_specs: str | Patch | dict[str, Any] | list[str | Patch | dict[str, Any]]) -> "Branch":
        """在当前分支上叠加补丁并执行 Level 1 毫秒级编译校验（不通过不覆盖有效模型但记录报错）."""
        self._vcs.apply_patches(self.name, patch_specs)
        return self

    def run(self, sample_every_sec: float = 60.0, reuse_runoff: bool = True, force: bool = False,
            *, watch_nodes: list[str] | None = None, watch_links: list[str] | None = None) -> RunRecording:
        """在当前分支上执行 Level 2 录制仿真，结果持久化到分支 run.db 与 history.json."""
        return self._vcs.run_branch(self.name, sample_every_sec, reuse_runoff, force,
                                    watch_nodes=watch_nodes, watch_links=watch_links)

    def recording(self) -> RunRecording:
        """打开当前分支已有的 SQLite 录像库（若未运行则先自动运行）."""
        previous = self.meta.get("metrics_summary") or {}
        return self._vcs.run_branch(self.name, **previous.get("run_options", {}))

    def diff(self, other: "str | Branch | None" = None) -> DiffReport:
        """对比 other（默认 'main'）-> self 的动作、造价与物理结果变化."""
        base_name = other.name if isinstance(other, Branch) else (other or self._vcs.base_branch)
        return self._vcs.diff(base_name, self.name)


def _canonical_patch_sig(p: Patch) -> str:
    return json.dumps(
        {"action": p.action, "args": list(p.args), "kwargs": p.kwargs},
        sort_keys=True,
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------------
# HydraulicVCS (轻量水力 Git)
# ---------------------------------------------------------------------------

class HydraulicVCS:
    """基于 branches/ 目录与 history.json 的轻量水力 Git 管理器."""

    def __init__(
        self,
        contract: TaskContract,
        workspace_dir: str | Path,
        compiler: PatchCompiler | None = None,
        sample_every_sec: float = 60.0,
    ) -> None:
        self.contract = contract
        self.workspace_dir = Path(workspace_dir).resolve()
        self.branches_dir = self.workspace_dir / "branches"
        self.cache_dir = self.workspace_dir / "runoff_cache"
        self.history_path = self.workspace_dir / "history.json"
        self.versions_dir = self.workspace_dir / "versions"
        self.acceptances_dir = self.workspace_dir / "acceptances"
        self.recordings_dir = self.workspace_dir / "recordings"
        self.base_branch = "main"
        self.sample_every_sec = sample_every_sec

        self.compiler = compiler or PatchCompiler(contract)
        self.runner = SimulationRunner(cache_dir=self.cache_dir)
        self._last_compile_reports: dict[str, CompileReport] = {}

        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.branches_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for path in (self.versions_dir, self.acceptances_dir, self.recordings_dir):
            path.mkdir(exist_ok=True)
        self._source = self._source_identity()
        self._write_lock = threading.RLock()

        self._init_or_load_history()

    def _source_identity(self) -> dict[str, str]:
        return {
            "base_sha256": sha256_file(self.contract.base_inp_path),
            "contract_sha256": sha256_file(self.contract.path),
            "rules_sha256": digest_json(self.contract.raw),
        }

    def _init_or_load_history(self) -> None:
        if self.history_path.exists():
            self._history = json.loads(self.history_path.read_text(encoding="utf-8"))
            if self._history.get("schema_version") != 2:
                raise RuntimeError("旧工作区没有不可变版本记录，请使用新目录并保留原历史。")
            self.version_id(self.base_branch)
            return
        self._history = {
            "schema_version": 2, "task_id": self.contract.task_id,
            "contract_path": str(self.contract.path), "base_branch": self.base_branch,
            "branches": {}, "commits": [],
        }
        self._commit(self.base_branch, "init", [], [], self.contract.base_inp_path.read_bytes(), {})

    @staticmethod
    def _branch_name(name: str) -> str:
        if (not name or name.strip() != name or name.endswith(".")
                or re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or Path(name).is_reserved()):
            raise ValueError(f"非法分支名: {name!r}")
        return name

    def version_record(self, version_id: str) -> dict[str, Any]:
        if not re.fullmatch(r"[0-9a-f]{64}", version_id):
            raise ValueError("无效版本号")
        path = self.versions_dir / f"{version_id}.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if digest_json(record) != version_id:
            raise RuntimeError("版本记录摘要不匹配")
        return record

    def version_path(self, version_id: str) -> Path:
        record = self.version_record(version_id)
        path = self.versions_dir / f"{version_id}.inp"
        if sha256_file(path) != record["inp_sha256"]:
            raise RuntimeError("模型快照内容与版本摘要不一致")
        return path

    def version_id(self, branch: str | Branch) -> str:
        name = branch.name if isinstance(branch, Branch) else branch
        return self._get_branch_meta(name)["version_id"]

    def _get_branch_meta(self, name: str) -> dict[str, Any]:
        if name not in self._history["branches"]:
            raise KeyError(f"分支 {name!r} 不存在")
        head = self._history["branches"][name]
        disk = json.loads(self.history_path.read_text(encoding="utf-8"))
        if disk["branches"].get(name, {}).get("version_id") != head["version_id"]:
            raise RuntimeError("另一工作区已变更该分支版本，请重新打开工作区")
        record = self.version_record(head["version_id"])
        if record["name"] != name or record["source"] != self._source_identity():
            raise RuntimeError("分支、母版或契约已变化，请在新工作区重新验收")
        if sha256_file(self.branches_dir / name / "model.inp") != record["inp_sha256"]:
            raise RuntimeError("分支文件与当前版本不一致，不能复用既有结果")
        return {**record, **deepcopy(head)}

    def _save_history(self) -> None:
        write_json(self.history_path, self._history)

    def _commit(self, name: str, op: str, parents: list[str], patches: list[str],
                data: bytes, metadata: dict[str, Any]) -> None:
        """Check heads again after slow simulations, then publish exactly the checked bytes."""
        with self._write_lock:
            if self.history_path.exists():
                disk = json.loads(self.history_path.read_text(encoding="utf8"))
                if disk["branches"] != self._history["branches"]:
                    raise RuntimeError("工作区在操作期间已变化，请重新打开")
            for branch, expected in metadata.get("expected_heads", {}).items():
                if self._history["branches"].get(branch, {}).get("version_id") != expected:
                    raise RuntimeError(f"分支 {branch} 已推进，请重新合并")
            self._publish(name, op, parents, patches, data, metadata)

    def _publish(self, name, op, parents, patches, data, metadata):
        self._branch_name(name)
        if op != "init" and name.casefold() == self.base_branch.casefold():
            raise ValueError("基准分支 'main' 为只读基线")
        if any(other.casefold() == name.casefold() and other != name for other in self.list_branches()):
            raise ValueError(f"分支名大小写冲突: {name!r}")
        previous = self._history["branches"].get(name)
        parent_ids = [self.version_id(p) for p in parents]
        if op == "apply" and previous:
            parents = list(previous["parents"])
        stamp = datetime.now().isoformat(timespec="microseconds")
        record = {
            "name": name, "op": op, "revision": uuid4().hex, "created_at": stamp,
            "updated_at": stamp, "parent": parents[0] if parents else None,
            "parents": parents, "parent_version_ids": parent_ids,
            "source": self._source, "inp_sha256": hashlib.sha256(data).hexdigest(),
            "patches": patches, "actions": [json.loads(_canonical_patch_sig(parse_patch(p))) for p in patches],
            "compile_passed": True, "errors": [],
            "warnings": metadata.get("warnings", []),
            "side_effects": metadata.get("side_effects", []),
            "estimated_cost_cny": metadata.get("estimated_cost_cny", 0.0),
        }
        if "merge_proof" in metadata and op == "merge":
            record["merge_proof"] = metadata["merge_proof"]
        if op == "apply":
            record["edit"] = metadata["edit"]
        record["intent_checks"] = metadata.get("intent_checks", [])
        vid = digest_json(record)
        (self.versions_dir / f"{vid}.inp").write_bytes(data)
        write_json(self.versions_dir / f"{vid}.json", record)
        bdir = self.branches_dir / name
        bdir.mkdir(exist_ok=True)
        model = bdir / "model.inp"
        bound = {}
        for branch, (result, db) in metadata.get("recordings", {}).items():
            summary = deepcopy(result)
            source_id = vid if branch == name else self.version_id(branch)
            sha = self.version_record(source_id)["inp_sha256"]
            key = digest_json([source_id, sha, summary["runtime"], summary["run_options"]])
            previous_run = (self._history["branches"].get(branch, {}).get("metrics_summary") or {})
            prior_db = self.recordings_dir / f"{key}.db"
            if (previous_run.get("cache_key") == key and prior_db.is_file()
                    and previous_run["db_sha256"] == sha256_file(prior_db)):
                # Do not replace an earlier handle with a staging run identifier.
                bound[branch] = previous_run
                continue
            summary.update(version_id=source_id, cache_key=key)
            atomic_write(self.recordings_dir / f"{key}.db", db.read_bytes())
            bound[branch] = summary
        atomic_write(model, data)
        previous_runs = {}
        for branch, summary in bound.items():
            if branch != name:
                previous_runs[branch] = self._history["branches"][branch]["metrics_summary"]
                self._history["branches"][branch]["metrics_summary"] = summary
        self._history["branches"][name] = {
            "version_id": vid, "parents": parents, "metrics_summary": bound.get(name),
        }
        self._history["commits"].append({
            "timestamp": stamp, "op": op, "branch": name,
            "version_id": vid, "parent_version_ids": parent_ids,
        })
        try:
            self._save_history()
        except Exception:
            self._history["commits"].pop()
            for branch, summary in previous_runs.items():
                self._history["branches"][branch]["metrics_summary"] = summary
            if previous:
                self._history["branches"][name] = previous
                atomic_write(model, self.version_path(previous["version_id"]).read_bytes())
            else:
                del self._history["branches"][name]
                model.unlink(missing_ok=True)
            raise
        self._last_compile_reports.pop(name, None)
        # This copy is advisory. A locked GUI reader must not turn an already
        # committed edit into a reported failure. The cache never reads the copy.
        try:
            if not bound:
                (bdir / "run.db").unlink(missing_ok=True)
            for branch, summary in bound.items():
                recording = self.recordings_dir / (summary["cache_key"] + ".db")
                atomic_write(self.branches_dir / branch / "run.db", recording.read_bytes())
        except OSError:
            pass

    def _commit_compiled(self, name: str, op: str, parents: list[str],
                         patches: list[str], report: CompileReport, *, edit: dict[str, Any]) -> None:
        with tempfile.TemporaryDirectory(dir=self.versions_dir) as td:
            path = report.write_inp(Path(td) / "model.inp")
            data = path.read_bytes()
            actual = read_inp_file(str(path))
            checks = check_intents(self.compiler, actual, describe(self.compiler, patches))
            if (not all(row["passed"] for row in checks)
                    or estimate_cost(self.contract, self.compiler._base_inp, actual) != report.estimated_cost_cny):
                raise ValueError("导出后的实际工程量或核价与目标不一致，保留原版本")
        self._commit(name, op, parents, patches, data, {
            "estimated_cost_cny": report.estimated_cost_cny,
            "warnings": report.warnings, "side_effects": report.side_effects,
            "intent_checks": checks, "edit": edit, "expected_heads": {name: edit["previous_version_id"]},
        })
        self._last_compile_reports[name] = report

    def list_branches(self) -> list[str]:
        return list(self._history["branches"])

    def get_history(self) -> dict[str, Any]:
        return deepcopy(self._history)

    def branch(self, name: str, from_branch: str | None = None, overwrite: bool = False) -> Branch:
        """Create a reference to a frozen parent. Recreating a name issues a new revision."""
        self._branch_name(name)
        if name in self._history["branches"] and not overwrite:
            self.version_id(name)
            return Branch(self, name)
        parent = from_branch or self.base_branch
        meta = self._get_branch_meta(parent)
        data = self.version_path(meta["version_id"]).read_bytes()
        self._commit(name, "branch", [parent], list(meta["patches"]), data, meta)
        return Branch(self, name)

    def apply_patches(
        self,
        branch_name: str,
        patch_specs: str | Patch | dict[str, Any] | list[str | Patch | dict[str, Any]],
        *,
        replace: bool = False,
    ) -> CompileReport:
        """Append patches or atomically replace the complete patch manifest."""
        meta = self._get_branch_meta(branch_name)
        if branch_name == self.base_branch:
            raise ValueError("基准分支 'main' 为只读基线，请先开辟新分支")
        new_items = patch_specs if isinstance(patch_specs, list) else [patch_specs]
        combined = [] if replace else list(meta["patches"])
        new_patches = [parse_patch(item) for item in new_items]
        if not replace and any(p.action == "add_storage" for p in new_patches):
            # Inherited hydraulic changes can increase a tank's capacity even
            # before its first explicit addition. Anchor this edit at its parent.
            inherited = describe(self.compiler, combined)
            parent = read_inp_file(str(self.version_path(meta["version_id"])))
            anchored = set()
            for patch in new_patches:
                if patch.action != "add_storage":
                    continue
                sid = str(patch.args[0] if patch.args else patch.kwargs.get("at", patch.kwargs.get("node", "")))
                if sid in anchored or sid not in self.compiler._base_inp["STORAGE"]:
                    continue
                anchored.add(sid)
                if f"storage:{sid}.added_m3" not in inherited:
                    extra = storage_volume_m3(parent, sid) - storage_volume_m3(self.compiler._base_inp, sid)
                    if extra > 1e-6:
                        combined.append(f"add_storage({sid!r}, volume_m3={extra!r})")
        combined.extend(str(item) for item in new_patches)
        report = self.compiler.compile(combined)
        if not report.passed:
            self._last_compile_reports[branch_name] = report
            raise ValueError(f"分支 {branch_name!r} 编译未通过：" + "；".join(report.errors))
        self._commit_compiled(branch_name, "apply", [branch_name], combined, report, edit={
            "mode": "replace" if replace else "append",
            "previous_version_id": meta["version_id"],
            "storage_reference": self.version_id(self.base_branch) if replace else meta["version_id"],
            "requested_patches": [str(item) for item in new_patches],
        })
        return report

    def run_ci(self, branch: str | Branch, *, notes: str = "", budget_cny: float | None = None,
               stress_budget: int = 8, stress_scenarios: list[str] | None = None,
               stress_criteria: dict[str, Any] | None = None,
               acceptance_criteria: dict[str, Any] | None = None, run_stress: bool = True,
               weakness_rules_path: str | Path | None = None, rules_fingerprint: str = ""):
        """Evaluate the snapshot and retain the inputs and complete outcome separately from HEAD."""
        from .ci import PhysicalCI
        from .rules import DEFAULT_STRESS_SCENARIOS, NON_CONTROL_STRESS_SCENARIOS, STRESS_LIMIT

        name = branch.name if isinstance(branch, Branch) else branch
        meta = self._get_branch_meta(name)
        vid = meta["version_id"]
        runtime = self._runtime_inputs(vid)
        rules_file = Path(weakness_rules_path).resolve() if weakness_rules_path else None
        rules_sha = sha256_file(rules_file) if rules_file else None
        options = deepcopy(dict(
            notes=notes, budget_cny=budget_cny, stress_budget=stress_budget,
            stress_scenarios=stress_scenarios, stress_criteria=stress_criteria,
            acceptance_criteria=acceptance_criteria, run_stress=run_stress,
        ))
        required = stress_scenarios
        if STRESS_LIMIT in (acceptance_criteria or {}):
            required = NON_CONTROL_STRESS_SCENARIOS
        elif required is None:
            required = DEFAULT_STRESS_SCENARIOS[:max(stress_budget, 0)] if run_stress else []
        ci = PhysicalCI(self.contract, work_root=self.workspace_dir / "ci_runs" / uuid4().hex[:12],
                        compiler=self.compiler, weakness_rules_path=rules_file)
        converted = {e["node"] for e in meta["side_effects"] if e.get("type") == "junction_converted_to_storage"}
        report = ci.run(self.version_path(vid), patches=meta["patches"],
                        converted_storage_junctions=converted, **options)
        record = {
            "version_id": vid, "inp_sha256": meta["inp_sha256"], "branch": name,
            "task_id": self.contract.task_id, "source": meta["source"], "runtime": runtime,
            "rules_fingerprint": rules_fingerprint, "options": options,
            "weakness_rules_path": str(rules_file) if rules_file else None,
            "weakness_rules_sha256": rules_sha,
            "required_scenarios": required,
            "executed_scenarios": [r["scenario_id"] for r in report.stress_results],
            "results": ci_results(report),
        }
        report.version_id = vid
        report.acceptance_id = digest_json(record)
        report.acceptance_record = json.loads(json.dumps(record, default=str))
        write_json(self.acceptances_dir / f"{report.acceptance_id}.json", record)
        self.assert_acceptance(name, report, rules_fingerprint=rules_fingerprint, require_complete=False)
        return report

    def assert_acceptance(self, branch: str | Branch, report: Any, *, rules_fingerprint: str | None = None,
                          require_complete: bool = True) -> None:
        """Reject stale, altered or insufficient evidence before reusing a verdict."""
        vid = self.version_id(branch)
        rec = report.acceptance_record
        if report.version_id != vid or rec.get("version_id") != vid:
            raise RuntimeError("分支版本已变化，请重新验收并审批")
        if (digest_json(rec) != report.acceptance_id
                or digest_json(rec["results"]) != digest_json(ci_results(report))):
            raise RuntimeError("验收结果发生变化，请重新验收")
        path = self.acceptances_dir / f"{report.acceptance_id}.json"
        if not path.exists() or digest_json(json.loads(path.read_text(encoding="utf-8"))) != report.acceptance_id:
            raise RuntimeError("验收记录缺失或被修改")
        rules_file = rec["weakness_rules_path"]
        if (rec["runtime"] != self._runtime_inputs(vid)
                or (rules_fingerprint is not None and rec["rules_fingerprint"] != rules_fingerprint)
                or (rules_file and sha256_file(Path(rules_file)) != rec["weakness_rules_sha256"])):
            raise RuntimeError("求解器、外部输入或任务规则已变化，请重新验收")
        required = rec["required_scenarios"]
        options = rec["options"]
        pressure_limit = (options["acceptance_criteria"] or {}).get("max_stress_worst_total_flood_10e6_ltr")
        if require_complete and (sorted(required) != sorted(rec["executed_scenarios"])
                or len(required) != len(set(required))
                or (not required and (pressure_limit is not None or options["stress_criteria"] or options["run_stress"]))):
            raise RuntimeError("缺少完整的压力情景验收，请重新验收")

    def _open_branch_recording(self, branch_name: str) -> RunRecording:
        meta = self._get_branch_meta(branch_name)
        ms = meta["metrics_summary"]
        return RunRecording(
            run_id=ms["run_id"],
            db_path=self.recordings_dir / f'{ms["cache_key"]}.db',
            inp_path=self.version_path(meta["version_id"]),
            steps=ms["steps"],
            duration_sec=ms["duration_sec"],
            rpt_metrics=ms["rpt_metrics"],
            used_runoff_cache=ms["used_runoff_cache"],
            saved_runoff_cache=ms["saved_runoff_cache"],
            runoff_cache_file=Path(ms["runoff_cache_file"]) if ms.get("runoff_cache_file") else None,
            runoff_cache_bypass_reason=ms["runoff_cache_bypass_reason"],
            elapsed_ms=ms["elapsed_ms"],
            sqlite_write_ms=ms["sqlite_write_ms"],
            _engine=self.runner.engine,
        )

    def _runtime_inputs(self, version_id: str) -> dict[str, Any]:
        path = self.version_path(version_id)
        cli = self.contract.official_swmm_cli_path
        return {
            "solver": solver_identity(),
            "official_solver": {p.name: sha256_file(p) for p in (cli, cli.with_name("swmm5.dll")) if p.exists()}
                               if cli else {},
            "external_inputs": external_inputs(path, self.contract.base_inp_path.parent),
        }

    def run_branch(
        self, branch_name: str, sample_every_sec: float | None = None,
        reuse_runoff: bool = True, force: bool = False, *,
        watch_nodes: list[str] | None = None, watch_links: list[str] | None = None,
    ) -> RunRecording:
        self.run_branches_parallel([branch_name], sample_every_sec, reuse_runoff, force,
                                   watch_nodes=watch_nodes, watch_links=watch_links)
        return self._open_branch_recording(branch_name)

    def run_branches_parallel(
        self, branch_names: list[str], sample_every_sec: float | None = None,
        reuse_runoff: bool = True, force: bool = False, *,
        watch_nodes: list[str] | None = None, watch_links: list[str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Use one cache identity for serial, parallel and replay entry points."""
        interval = float(self.sample_every_sec if sample_every_sec is None else sample_every_sec)
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("采样间隔必须是非负的有限值")
        options = dict(sample_every_sec=interval, reuse_runoff=reuse_runoff,
                       watch_nodes=watch_nodes, watch_links=watch_links)
        if reuse_runoff and len(branch_names) > 1:
            self.run_branch(self.base_branch, **options)
        jobs: list[dict[str, Any]] = []
        results: dict[str, dict[str, Any]] = {}
        for name in dict.fromkeys(branch_names):
            meta = self._get_branch_meta(name)
            vid = meta["version_id"]
            runtime = self._runtime_inputs(vid)
            key = digest_json([vid, meta["inp_sha256"], runtime, options])
            db = self.recordings_dir / f"{key}.db"
            previous = meta.get("metrics_summary") or {}
            if (not force and previous.get("cache_key") == key and db.exists()
                    and previous["db_sha256"] == sha256_file(db)):
                results[name] = previous
                continue
            jobs.append(dict(branch=name, version_id=vid, cache_key=key, run_options=options,
                             inp_path=self.version_path(vid), db_path=db, runtime=runtime,
                             cache_dir=self.cache_dir / digest_json(runtime)[:20]))

        for job, summary in zip(jobs, _map_branch_jobs(jobs)):
            name, vid = job["branch"], job["version_id"]
            if self.version_id(name) != vid or self._runtime_inputs(vid) != job["runtime"]:
                raise RuntimeError("仿真期间候选或外部输入已变化，结果未绑定到当前分支")
            # Preserve the historical branch/run.db interface. Recorded handles use
            # versioned paths so later resampling never changes an earlier handle.
            atomic_write(self.branches_dir / name / "run.db", job["db_path"].read_bytes())
            self._history["branches"][name]["metrics_summary"] = deepcopy(summary)
            self._save_history()
            results[name] = summary
        return results

    def diff(self, branch_a: str | Branch, branch_b: str | Branch) -> DiffReport:
        """对比两分支的补丁差异、造价差与节点水力真相差异."""
        a_name = branch_a.name if isinstance(branch_a, Branch) else branch_a
        b_name = branch_b.name if isinstance(branch_b, Branch) else branch_b

        # Validate both names before parallel execution can warm the base cache.
        self._get_branch_meta(a_name)
        self._get_branch_meta(b_name)
        self.run_branches_parallel([a_name, b_name])
        return compare_branches(
            a_name, b_name, self._get_branch_meta(a_name), self._get_branch_meta(b_name)
        )

    def _merge_base(self, ids: list[str]) -> str:
        """Find the unique maximal common ancestor of immutable version IDs."""
        parents = {}
        common = None
        for head in ids:
            seen, todo = set(), [head]
            while todo:
                vid = todo.pop()
                if vid in seen:
                    continue
                seen.add(vid)
                if vid not in parents:
                    record = self.version_record(vid)
                    if record["source"] != self._source:
                        raise ValueError("祖先版本的母版或规则不同")
                    parents[vid] = record["parent_version_ids"]
                todo.extend(parents[vid])
            common = seen if common is None else common & seen
        best = common - {parent for child in common for parent in parents[child]}
        if len(best) != 1:
            # Criss-cross merges can have two incomparable merge bases.
            # If all heads are semantically identical, no further edit is needed.
            if not best or len({self.version_record(v)["inp_sha256"] for v in ids}) != 1:
                raise ValueError(f"共同祖先不唯一 {sorted(best)}")
            return min(best)
        return best.pop()

    def _stage_runs(self, sources, ancestor, target, candidate, scratch):
        """Simulate in scratch space; the commit is the first write to any branch."""
        options = dict(sample_every_sec=float(self.sample_every_sec), reuse_runoff=True,
                       watch_nodes=None, watch_links=None)
        runtime = self._runtime_inputs(ancestor)
        cache = self.cache_dir / digest_json(runtime)[:20]
        if runtime["external_inputs"]:
            raise ValueError("合并前需将外部引用固定到可复现的自包含模型")
        paths = {name: self.version_path(vid) for name, vid in sources.items()}
        paths[target] = candidate
        base_path = self.version_path(ancestor)
        unique = {}
        hashes = {}
        for name, path in [(None, base_path), *paths.items()]:
            sha = sha256_file(path)
            hashes[name] = sha
            if sha in unique:
                continue
            unique[sha] = dict(version_id=sha, cache_key=sha, run_options=options,
                               inp_path=path, db_path=scratch / f"{sha}.db",
                               runtime=runtime, cache_dir=cache)

        def validate(summary):
            rpt = summary["rpt_metrics"]
            vol = rpt.get("total_flood_10e6_ltr")
            if (not summary["steps"] or rpt.get("has_error") or vol is None
                    or not math.isfinite(vol) or vol < 0):
                raise ValueError(f"合并对照仿真无有效输出 {rpt.get('error_lines', [])[:2]}")
            return summary

        first = hashes[None]
        results = {first: validate(_parallel_branch_run_worker(unique[first]))}
        jobs = [v for k, v in unique.items() if k != first]
        for job, summary in zip(jobs, _map_branch_jobs(jobs)):
            results[job["cache_key"]] = validate(summary)
        if self._runtime_inputs(ancestor) != runtime:
            raise RuntimeError("合并计算期间求解器或外部输入已变化")
        for name, path in paths.items():
            if sha256_file(path) != hashes[name]:
                raise RuntimeError(f"计算期间 {name} 的模型发生变化")
        recordings = {name: (results[hashes[name]], unique[hashes[name]]["db_path"]) for name in paths}
        base_name = self.version_record(ancestor)["name"]
        if base_name not in paths and self._history["branches"].get(base_name, {}).get("version_id") == ancestor:
            recordings[base_name] = (results[first], unique[first]["db_path"])
        return {name: results[sha] for name, sha in hashes.items()}, recordings

    def merge(self, branches: list[str | Branch], target_name: str | None = None) -> MergeResult:
        """Three-way field merge, physical reconstruction and verification before publication."""
        t0 = time.perf_counter()
        names = [b.name if isinstance(b, Branch) else b for b in branches]
        if len(names) < 2 or len(set(names)) != len(names):
            raise ValueError("merge() 至少需要两个不同的源分支")
        if any(isinstance(b, Branch) and b._vcs is not self for b in branches):
            raise ValueError("不能合并来自其他工作区的分支句柄")
        target = self._branch_name(target_name or f"merge_{'_'.join(names)}")
        if target in names or target.casefold() == self.base_branch.casefold():
            raise ValueError("合并目标不能覆盖来源或基准分支")
        heads = {n: self._get_branch_meta(n) for n in names}
        ids = {n: meta["version_id"] for n, meta in heads.items()}
        old_target = self.version_id(target) if target in self.list_branches() else None
        result = MergeResult(None, names, False, interaction="合并冲突")

        def fail(details, errors=()):
            result.conflict_details = details
            result.conflicts = [
                f"{d['code']} {' → '.join(d['path'])} 预期 {d['expected']}，实际 {d['actual']}。{d['suggestion']}"
                for d in details
            ]
            result.compile_errors = list(errors)
            result.elapsed_ms = round((time.perf_counter() - t0)*1000, 2)
            return result

        try:
            ancestor = self._merge_base(list(ids.values()))
            result.base_version_id = ancestor
            base = describe(self.compiler, self.version_record(ancestor)["patches"])
            states = {n: describe(self.compiler, m["patches"]) for n, m in heads.items()}
            merged, changes, conflicts = merge_states(base, states)
        except (ValueError, KeyError, TypeError) as exc:
            return fail([issue("BASE_CONFLICT", names, "唯一可重放共同祖先", str(exc), "从同一已确认版本重新分叉。")])
        if conflicts:
            return fail(conflicts)
        result.dependencies = inspect_dependencies(self.compiler._base_inp, merged)
        typed = [issue("CONTROL_COLLISION", d["path"], "每个规则名只控制声明的设施",
                       d["path"][1], "给各设施指定不同的 rule_name。")
                 for d in result.dependencies if d["kind"] == "joint" and d["path"][1].startswith("rule:")]
        if typed:
            return fail(typed)
        patches = [merged[k].expression() for k in sorted(merged)]
        report = self.compiler.compile(patches)
        result.compile_warnings = list(report.warnings)
        result.estimated_cost_cny = report.estimated_cost_cny
        if not report.passed:
            details = list(report.conflicts)
            if not details:
                for msg in report.errors:
                    affected = next((edge["path"] for edge in result.dependencies
                                     if any(item.split(":")[-1].split(".")[0] in msg for item in edge["path"])), None)
                    details.append(issue("JOINT_CONSTRAINT", affected or list(sorted(merged)) or names,
                                         "联合方案满足项目几何和动作约束", msg,
                                         "调整冲突管径、衔接方式或相关节点后重新合并。"))
            return fail(details, report.errors)

        with tempfile.TemporaryDirectory(prefix="merge_", dir=self.versions_dir) as work:
            scratch = Path(work)
            candidate = report.write_inp(scratch / "candidate.inp")
            frozen_bytes = candidate.read_bytes()
            try:
                inp = read_inp_file(str(candidate))
                checks = check_intents(self.compiler, inp, merged)
                cost = estimate_cost(self.contract, self.compiler._base_inp, inp)
                checks.append(dict(key="cost", expected=report.estimated_cost_cny, actual=cost, unit="CNY",
                                   tolerance=0.0, passed=cost == report.estimated_cost_cny))
                result.intent_checks = checks
                broken = [issue("ROUND_TRIP", [row["key"]], row["expected"], row["actual"],
                                "检查导出精度、曲线或节点联动。") for row in checks if not row["passed"]]
                audit = self.contract.verify_inp(candidate, report.converted_storage_junctions)
                broken += [issue("CONTRACT", [target], "满足锁定字段与权限", message, "恢复未经授权的字段。")
                           for message in audit.violations]
                if broken:
                    return fail(broken)
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                return fail([issue("SERIALIZATION", [target], "导出文件可核验", str(exc), "检查曲线、单位与字段。")])
            try:
                summaries, recordings = self._stage_runs(ids, ancestor, target, candidate, scratch)
                if candidate.read_bytes() != frozen_bytes:
                    raise RuntimeError("合并候选与已检查字节不一致")
            except Exception as exc:
                return fail([issue("SIMULATION", [*names, target], "有效的基准、来源与候选仿真输出",
                                   str(exc), "检查模型和求解器后重试，目标未更新。")])

            delta_keys = [k for keys in changes.values() for k in keys]
            comparable = all(changes.values()) and len(set(delta_keys)) == len(delta_keys)
            self._compare_merge(result, summaries, target, comparable)
            proof = dict(base_version_id=ancestor, sources=ids, deltas={n: sorted(v) for n,v in changes.items()},
                         dependencies=result.dependencies, interaction=result.interaction,
                         interaction_reason=result.interaction_reason,
                         expected_reduction=result.additive_expected_reduction_10e6_ltr if comparable else None,
                         actual_reduction=result.merged_actual_reduction_10e6_ltr)
            self._commit(target, "merge", names, patches, frozen_bytes, {
                "warnings": report.warnings, "side_effects": report.side_effects,
                "estimated_cost_cny": cost, "intent_checks": checks, "merge_proof": proof,
                "expected_heads": {**ids, target: old_target}, "recordings": recordings,
            })
            self._last_compile_reports[target] = report
        result.passed = True
        result.merged_branch = Branch(self, target)
        result.elapsed_ms = round((time.perf_counter() - t0)*1000, 2)
        return result

    @staticmethod
    def _compare_merge(result, summaries, target, comparable):
        """Measure all marginal quantities from one frozen ancestor."""
        base = summaries[None]["rpt_metrics"]
        final = summaries[target]["rpt_metrics"]
        sources = {n: summaries[n]["rpt_metrics"] for n in result.source_branches}
        total = "total_flood_10e6_ltr"
        result.base_flood_10e6_ltr = base[total]
        result.branch_flood_reductions = {n: round(base[total] - m[total], 4) for n, m in sources.items()}
        actual = round(base[total] - final[total], 4)
        result.merged_actual_reduction_10e6_ltr = actual
        if not comparable:
            result.interaction = "不适用"
            result.interaction_reason = "存在空增量或重复意图，不能将来源分支作为独立措施相加。"
            return
        expected = round(sum(result.branch_flood_reductions.values()), 4)
        delta = round(actual - expected, 4)
        result.additive_expected_reduction_10e6_ltr = expected
        result.interaction_delta_10e6_ltr = delta
        result.interaction_ratio = round(actual / expected, 4) if abs(expected) > 1e-4 else None
        eps = max(0.05, abs(expected) * 0.03)
        if delta > eps:
            result.interaction = "互相加强"
        elif abs(delta) <= eps:
            result.interaction = "独立叠加"
        elif actual < max(result.branch_flood_reductions.values()) - eps:
            result.interaction = "互相抵消"
        else:
            result.interaction = "互相替代"
        all_nodes = set().union(*(r["node_floods"] for r in (base, final, *sources.values())))
        for node in sorted(all_nodes):
            def volume(rpt):
                return rpt["node_floods"].get(node, {}).get("vol_10e6_ltr", 0.0)
            old, new = volume(base), volume(final)
            predicted = sum(old - volume(m) for m in sources.values())
            if max(abs(old-new), abs(predicted)) > .001:
                result.node_interactions.append(dict(
                    node=node, base_vol_10e6_ltr=old, merged_vol_10e6_ltr=new,
                    expected_sum_reduction=round(predicted, 3), actual_merged_reduction=round(old-new, 3),
                    delta_10e6_ltr=round(old-new-predicted, 3)))
        result.node_interactions.sort(key=lambda x: abs(x["delta_10e6_ltr"]), reverse=True)


# ---------------------------------------------------------------------------
# Top-level Workspace Facade (`ace.open(...)`)
# ---------------------------------------------------------------------------

class Workspace:
    """SWMM-ACE 统一工作区入口（串联部件 1 编译 + 部件 2 录像 + 部件 3 水力 Git）."""

    def __init__(self, contract_path: str | Path, workspace_dir: str | Path | None = None) -> None:
        self.contract = TaskContract.load(contract_path)
        wdir = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else (self.contract.path.parent.parent / "runs" / self.contract.task_id).resolve()
        )
        self.vcs = HydraulicVCS(contract=self.contract, workspace_dir=wdir)

    @property
    def compiler(self) -> PatchCompiler:
        return self.vcs.compiler

    @property
    def runner(self) -> SimulationRunner:
        return self.vcs.runner

    def run(self, branch_name: str = "main", sample_every_sec: float = 60.0, reuse_runoff: bool = True,
            *, watch_nodes: list[str] | None = None, watch_links: list[str] | None = None) -> RunRecording:
        return self.vcs.run_branch(branch_name, sample_every_sec, reuse_runoff,
                                   watch_nodes=watch_nodes, watch_links=watch_links)

    def patch(self, patch_specs: str | Patch | dict[str, Any] | list[str | Patch | dict[str, Any]]) -> CompileReport:
        return self.compiler.compile(patch_specs)

    def branch(self, name: str, from_branch: str | None = None, overwrite: bool = False) -> Branch:
        return self.vcs.branch(name, from_branch=from_branch, overwrite=overwrite)

    def diff(self, branch_a: str | Branch, branch_b: str | Branch) -> DiffReport:
        return self.vcs.diff(branch_a, branch_b)

    def merge(self, branches: list[str | Branch], target_name: str | None = None) -> MergeResult:
        return self.vcs.merge(branches, target_name=target_name)

    def ci(
        self,
        branch: str | Branch,
        notes: str = "",
        budget_cny: float | None = None,
        stress_budget: int = 8,
        stress_scenarios: list[str] | None = None,
        stress_criteria: dict[str, Any] | None = None,
        acceptance_criteria: dict[str, Any] | None = None,
        run_stress: bool = True,
        weakness_rules_path: str | Path | None = None,
        rules_fingerprint: str = "",
    ):
        """对当前版本执行物理验收并绑定结果。"""
        return self.vcs.run_ci(
            branch, notes=notes, budget_cny=budget_cny, stress_budget=stress_budget,
            stress_scenarios=stress_scenarios, stress_criteria=stress_criteria,
            acceptance_criteria=acceptance_criteria, run_stress=run_stress,
            weakness_rules_path=weakness_rules_path, rules_fingerprint=rules_fingerprint,
        )

    def pull_request(
        self,
        branch: str | Branch,
        notes: str = "",
        ci_report=None,
        budget_cny: float | None = None,
        stress_budget: int = 8,
        acceptance_criteria: dict[str, Any] | None = None,
        run_stress: bool = True,
        stress_scenarios: list[str] | None = None,
        stress_criteria: dict[str, Any] | None = None,
        rules_fingerprint: str = "",
    ):
        """为指定分支生成 Markdown 改造 PR 审图单（含动作、造价、水力对比与 CI 裁决）."""
        from .release import PRReleaseManager

        mgr = PRReleaseManager(contract=self.contract, vcs=self.vcs)
        return mgr.create_pull_request(
            branch=branch,
            notes=notes,
            ci_report=ci_report,
            budget_cny=budget_cny,
            stress_budget=stress_budget,
            acceptance_criteria=acceptance_criteria,
            run_stress=run_stress,
            stress_scenarios=stress_scenarios,
            stress_criteria=stress_criteria,
            rules_fingerprint=rules_fingerprint,
        )

    def release(
        self,
        pr_or_branch,
        release_dir: str | Path | None = None,
        require_approval: bool = False,
        official_cli_path: str | Path | None = None,
        notes: str = "",
    ):
        """导出标准 .inp 并调用官方原版 EPA SWMM 复算，签发证据包."""
        from .release import PRReleaseManager

        mgr = PRReleaseManager(contract=self.contract, vcs=self.vcs)
        return mgr.release(
            pr_or_branch=pr_or_branch,
            release_dir=release_dir,
            require_approval=require_approval,
            official_cli_path=official_cli_path,
            notes=notes,
        )


def open_workspace(contract_path: str | Path, workspace_dir: str | Path | None = None) -> Workspace:
    """打开考场契约工作区 (`ace.open(...)`)."""
    return Workspace(contract_path=contract_path, workspace_dir=workspace_dir)
