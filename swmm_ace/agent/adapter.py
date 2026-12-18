"""Structured SWMM-ACE actions for a local agent loop."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

from swmm_api import read_inp_file

import swmm_ace as ace
from swmm_ace.compiler import parse_patch
from swmm_ace.intents import describe
from swmm_ace.provenance import digest_json, sha256_file
from swmm_ace.rules import BUDGET_TOLERANCE_CNY, EffectiveRules, resolve_rules

from .cold_judge import SWMM_INPROC_LOCK, _eval_calib_bundle, _official
from .design_search import KEEP_CURRENT, REVERT_BASE, _run_design_coordinate_search
from .hydro_search import (
    HYDRO_FIELD_ALIASES,
    HYDRO_OPT_DEFAULT_BOUNDS,
    _run_scipy_hydro_optimizer,
    hydro_parameters,
)


def _network_assets(inp):
    return {
        "conduits": {
            k: {
                "from": link.from_node,
                "to": link.to_node,
                "length": link.length,
                "diameter_m": inp.XSECTIONS[k].height,
            }
            for k, link in inp.CONDUITS.items()
        },
        "storages": list(inp.STORAGE.keys()),
    }


def _public_observations(task_spec, root):
    return json.loads((root / task_spec["obs_public_json"]).read_text(encoding="utf-8"))


def _hydro_bounds(contract):
    """Filter the contract bounds to the parameter names supported by the optimizer."""
    return {
        key: (float(bounds[0]), float(bounds[1]))
        for fields in (contract.parameter_bounds or {}).values()
        if isinstance(fields, dict)
        for key, bounds in fields.items()
        if key in HYDRO_OPT_DEFAULT_BOUNDS and isinstance(bounds, (list, tuple)) and len(bounds) == 2
    }


def _local_rules(path: Path, budget: float) -> EffectiveRules:
    """Bind a stand-alone retrofit contract without assuming a benchmark or stress set."""
    contract = ace.TaskContract.load(path)
    if not contract.allowed_actions or not contract.allowed_actions <= {"upgrade_conduit", "add_storage"}:
        raise ValueError("Local mode requires a retrofit contract.")
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("Supply a positive budget_cny.")
    locked = contract.raw["model"].get("locked_hash")
    if locked and contract.compute_locked_hash() != locked:
        raise ValueError("Locked sections differ from the baseline contract.")
    manifest = {
        "contract": sha256_file(path),
        "baseline": sha256_file(contract.base_inp_path),
        "budget_cny": budget,
        "acceptance": {},
        "stress_scenarios": [],
        "stress_criteria": {},
    }
    return EffectiveRules(contract, json.dumps(manifest), digest_json(manifest))


class NativeToolAdapter:
    """Execute one structured action at a time in a fresh, local workspace.

    Pass a retrofit YAML path with budget_cny for local use. Pass a complete
    benchmark task dictionary and its root for contract-specific evaluation.
    """

    def __init__(
        self,
        task: str | Path | dict[str, Any],
        work_dir: str | Path,
        *,
        budget_cny: float | None = None,
        root: str | Path = ".",
    ) -> None:
        self.root = Path(root).resolve()
        if isinstance(task, dict):
            if budget_cny is not None:
                raise ValueError("Benchmark budgets are specified by the task.")
            self.task_spec = task
            self._resolve = lambda: resolve_rules(self.task_spec, self.root)
        else:
            path = (self.root / task).resolve()
            if budget_cny is None:
                raise ValueError("Supply a positive budget_cny for a local retrofit.")
            self.task_spec = {"family": "local_retrofit"}
            self._resolve = lambda: _local_rules(path, float(budget_cny))
        self.rules = self._resolve()
        self.work_dir = Path(work_dir).resolve()
        workspace = self.work_dir / "ace_ws"
        if workspace.exists():
            raise FileExistsError("Start a new session in a fresh work directory.")
        self.ws = ace.open(self.rules.contract.path, workspace_dir=workspace)
        self.default_branch = "work"
        self.ws.branch(self.default_branch, from_branch="main", overwrite=True)
        self.submitted = False
        self.released = False  # 实验交付标志，不等于工程师审批
        self.candidate_branch = self.default_branch
        self.submitted_version: str | None = None
        self.notes = ""
        self.ci_time_sec = 0.0
        self.checks: list[dict[str, Any]] = []
        self._sample_sec: dict[str, float] = {}
        self.design_ledger = []

    def _branch_name(self, raw: Any, *, writable: bool = False) -> str:
        name = str(raw)
        if (
            not re.fullmatch(r"[\w.-]+", name)
            or name.endswith(".")
            or Path(name).is_reserved()
            or (writable and name.casefold() == "main")
        ):
            raise ValueError(f"非法或只读分支名 {name!r}")
        # Windows 下避免别名覆盖另一分支的活跃文件。
        for existing in self.ws.vcs.list_branches():
            if existing != name and existing.casefold() == name.casefold():
                raise ValueError(f"分支名大小写不一致，已有 {existing!r}")
        return name

    def available_tools(self) -> list[str]:
        tools = [
            "inspect",
            "patch",
            "run",
            "sql",
            "ci",
            "submit",
            "events",
            "replay",
            "branch",
            "diff",
            "merge",
        ]
        if self.task_spec["family"] == "hydrologic_calibration":
            tools.extend(["eval_public_calib", "tune_hydro_batch", "optimize_hydro_contract"])
        elif self.rules.contract.official_swmm_cli_path is not None:
            tools.append("optimize_design_contract")
        return tools

    def _solver(self) -> Path:
        cli = self.rules.contract.official_swmm_cli_path
        if cli is None:
            raise ValueError("Configure model.official_swmm_cli in the task contract.")
        return cli

    def _public_report(self, inp_path: Path, work_dir: Path) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(dir=work_dir) as temp:
            summary, _ = _official(inp_path, Path(temp), self._solver())
            return summary

    def execute_tool(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if self.submitted:
            return {"error": "本局已提交，不能继续修改。", "version_id": self.submitted_version}
        result = self._dispatch(tool_name, args, self._public_report)
        branch = result.get("applied_branch") or result.get("branch") or result.get("target")
        if branch in self.ws.vcs.list_branches() and "version_id" not in result:
            return {"version_id": self.ws.vcs.version_id(branch), **result}
        return result

    def _patch_map(self, branch: str, new: list[Any] | None = None) -> dict[tuple[str, str], str]:
        """Keep native cumulative targets. Adapter edits replace only the named fields."""
        state = describe(self.ws.compiler, self.ws.vcs._get_branch_meta(branch)["patches"])
        state.update(describe(self.ws.compiler, new or [], upsert=True))
        result = {}
        for key, intent in sorted(state.items()):
            expr = intent.expression()
            target = key if intent.kind == "parameter" else intent.asset
            result[parse_patch(expr).action, target] = expr
        return result

    def _v2_apply_upsert(
        self, branch: str, raw_patches: list[Any], reset: bool = False, from_branch: str = "main"
    ) -> dict[str, Any]:
        self._branch_name(branch, writable=True)
        source = from_branch if reset or branch not in self.ws.vcs.list_branches() else branch
        try:
            patch_list = list(self._patch_map(source, raw_patches).values())
        except (TypeError, ValueError, KeyError) as exc:
            error = str(exc)
            return {"applied_branch": branch, "passed": False, "errors": [error]}
        rep = self.ws.compiler.compile(patch_list)
        if not rep.passed:
            return {
                "applied_branch": branch,
                "passed": False,
                "errors": rep.errors,
                "warnings": rep.warnings,
                "side_effects": rep.side_effects[:12],
                "note": "编译未通过，当前分支原有有效模型未受破坏。",
            }

        if branch not in self.ws.vcs.list_branches() or (reset and branch != source):
            self.ws.branch(branch, from_branch=source, overwrite=True)
        rep = self.ws.vcs.apply_patches(branch, patch_list, replace=True)
        return self._patch_feedback(branch, rep)

    def _patch_feedback(self, branch, rep):
        self.candidate_branch = branch
        self.notes = ""
        budget = self.rules.budget_cny
        budget_exceeded = (
            self.task_spec["family"] != "hydrologic_calibration"
            and budget > 0.0
            and rep.estimated_cost_cny > budget + BUDGET_TOLERANCE_CNY
        )
        out: dict[str, Any] = {
            "applied_branch": branch,
            "passed": True,
            "errors": [],
            "warnings": rep.warnings,
            "side_effects": rep.side_effects[:12],
            "estimated_cost_cny": rep.estimated_cost_cny,
            "budget_cny": budget,
            "budget_exceeded": budget_exceeded,
            "needs_rationale": rep.needs_rationale,
        }
        if budget_exceeded:
            out["budget_warning"] = (
                f"当前方案造价 {rep.estimated_cost_cny:,.0f} 元已超预算上限 {budget:,.0f} 元，请下调管径/调蓄容积（直接再用同对象覆盖 patch 即可，不会累加！）或切到新分支重配。"
            )
        return out

    def _optimize_design(self, branch, args, run_report):
        """Compile the complete branch and reject infeasible trials before routing."""
        self._branch_name(branch, writable=True)
        current_path = self.ws.vcs.version_path(self.ws.vcs.version_id(branch))
        model = read_inp_file(str(current_path))
        base = read_inp_file(str(self.ws.vcs.version_path(self.ws.vcs.version_id("main"))))
        pipes = list(dict.fromkeys(str(c) for c in args.get("conduits") or [] if str(c) in model.CONDUITS))
        tanks = list(
            dict.fromkeys(
                str(s)
                for s in args.get("storages") or []
                if str(s) in base.STORAGE or str(s) in base.JUNCTIONS
            )
        )
        if not pipes and not tanks:
            return {"error": "请指定至少一个有效 conduits 或 storages 节点清单进行契约感知寻优"}
        if self.task_spec["family"] == "local_retrofit":
            focus = args.get("focus_nodes") or []
            if any(n not in model.JUNCTIONS and n not in model.STORAGE for n in focus):
                raise ValueError("Unknown local focus node.")
        else:
            focus = args.get("focus_nodes") or ["CSO7", "CSO8", "CSO9", "CSO10"]
        current = {cid: float(model.XSECTIONS[cid].height) for cid in pipes}
        original = {cid: float(base.XSECTIONS[cid].height) for cid in pipes}
        current_map = self._patch_map(branch)
        initial_vol = {}
        for nid in tanks:
            expr = current_map.get(("add_storage", nid))
            initial_vol[nid] = float(parse_patch(expr).kwargs["volume_m3"]) if expr else 0.0
        budget = self.rules.budget_cny
        folder = self.work_dir / f"v2_opt_des_{branch}"
        folder.mkdir(exist_ok=True)
        path = folder / "cand.inp"
        rejected = 0

        def evaluate(c_map, s_map):
            nonlocal rejected
            edits = dict(current_map)
            for cid, move in c_map.items():
                if move == KEEP_CURRENT:
                    continue
                key = ("upgrade_conduit", cid)
                if move == REVERT_BASE:
                    edits.pop(key, None)
                else:
                    edits[key] = f"upgrade_conduit({cid!r}, to={move!r}, align='crown')"
            for nid, volume in s_map.items():
                if volume == initial_vol[nid]:
                    continue
                key = ("add_storage", nid)
                if volume:
                    edits[key] = f"add_storage({nid!r}, volume_m3={volume})"
                else:
                    edits.pop(key, None)
            patches = list(edits.values())
            rep = self.ws.compiler.compile(patches)
            cost = rep.estimated_cost_cny
            result = {"valid": False, "solver_runs": 0, "cost_cny": cost}
            if not rep.passed or rep.compiled_inp is None:
                rejected += 1
                return dict(result, errors=rep.errors)
            if budget > 0 and cost > budget + BUDGET_TOLERANCE_CNY:
                rejected += 1
                return dict(result, errors=["budget_exceeded"])
            unchanged = edits == current_map
            if unchanged:
                shutil.copy2(current_path, path)
            else:
                rep.write_inp(path)
            result.update(candidate_sha256=sha256_file(path), solver_runs=1)
            try:
                report = run_report(path, folder)
            except (ValueError, subprocess.SubprocessError) as exc:
                return dict(result, errors=[str(exc)])
            if report.get("has_error"):
                return dict(result, errors=["SWMM"])
            nodes = report.get("node_floods", {})
            total = float(report.get("total_flood_10e6_ltr", 999.0))
            local = sum(float(nodes.get(n, {}).get("vol_10e6_ltr", 0.0)) for n in focus)
            score = total + 8.0 * local + 0.02 * (cost / 1e6)
            return dict(result, valid=True, score=score, patches=patches, unchanged=unchanged, report=rep)

        rows = []
        self.design_ledger.append(rows)
        best_c, best_s, winner, meta = _run_design_coordinate_search(
            pipes,
            tanks,
            current,
            initial_vol,
            evaluate,
            int(args.get("max_evals", 60)),
            base_diameters=original,
            ledger=rows,
        )
        meta["compiler_rejected_candidates"] = rejected
        if winner is None:
            result = {"ok": False, "passed": False, "error": "契约感知寻优未找到可行组合", "optimizer": meta}
            result["probe_compiler_errors"] = next(
                (r["errors"] for r in reversed(rows) if not r["solver_runs"] and r.get("errors")), []
            )
            return result
        # A complete manifest permits deletion of an earlier target. Never reset the
        # branch before the successful atomic commit, or rewrite a winning incumbent.
        rep = (
            winner["report"]
            if winner["unchanged"]
            else self.ws.vcs.apply_patches(branch, winner["patches"], replace=True)
        )
        result = self._patch_feedback(branch, rep)
        result.update(
            run_summary=self._run_summary(branch), optimizer=meta, best_conduits=best_c, best_storages=best_s
        )
        return result

    def _dispatch(self, tool_name: str, args: dict[str, Any], run_report) -> dict[str, Any]:
        if tool_name not in self.available_tools():
            return {"error": f"Unavailable tool {tool_name!r}", "available": self.available_tools()}

        def _resolve_branch(raw_b: Any) -> str:
            bname = str(raw_b or self.default_branch)
            return self.default_branch if bname == "main" else self._branch_name(bname)

        if tool_name == "inspect":
            branch = _resolve_branch(args.get("branch"))
            b_inp = read_inp_file(str(self.ws.vcs.branches_dir / branch / "model.inp"))
            return {
                "branch": branch,
                **_network_assets(b_inp),
                "subcatchments": {
                    k: {"area": v.area, **hydro_parameters(b_inp, k)} for k, v in b_inp.SUBCATCHMENTS.items()
                },
            }

        if tool_name == "tune_hydro_batch":
            branch = _resolve_branch(args.get("branch"))
            updates = list(args.get("updates", []))
            sc_fields = {"imperviousness", "width", "slope"}
            sa_fields = {"n_imperv", "n_perv", "storage_imperv", "storage_perv"}
            inf_fields = {"rate_max", "rate_min", "decay"}
            patch_strs: list[str] = []
            for u in updates:
                sc = str(u.get("subcatchment", "")).strip()
                sc_kw, sa_kw, inf_kw = [], [], []
                for rk, rv in u.items():
                    if rk == "subcatchment":
                        continue
                    k = HYDRO_FIELD_ALIASES.get(rk.lower(), rk.lower())
                    val = float(rv)
                    if k in sc_fields:
                        sc_kw.append(f"{k}={val}")
                    elif k in sa_fields:
                        sa_kw.append(f"{k}={val}")
                    elif k in inf_fields:
                        inf_kw.append(f"{k}={val}")
                    else:
                        return {
                            "error": f"不支持的率定字段 {rk!r}，允许: {sorted(sc_fields | sa_fields | inf_fields)}"
                        }
                if sc_kw:
                    patch_strs.append(f"tune_parameter('subcatchment:{sc}', {', '.join(sc_kw)})")
                if sa_kw:
                    patch_strs.append(f"tune_parameter('subarea:{sc}', {', '.join(sa_kw)})")
                if inf_kw:
                    patch_strs.append(f"tune_parameter('infiltration:{sc}', {', '.join(inf_kw)})")
            res = self._v2_apply_upsert(branch, patch_strs, reset=bool(args.get("reset", False)))
            if res.get("passed") and args.get("auto_eval", True):
                res["public_calib"] = self._public_calib(branch)
            return res

        if tool_name == "optimize_hydro_contract":
            branch = _resolve_branch(args.get("branch"))
            if branch not in self.ws.vcs.list_branches():
                self.ws.branch(branch, from_branch="main", overwrite=True)
            b_inp = self.ws.vcs.branches_dir / branch / "model.inp"
            main_inp = self.ws.vcs.branches_dir / "main" / "model.inp"
            obs = _public_observations(self.task_spec, self.root)
            per_sc, meta = _run_scipy_hydro_optimizer(
                start_inp_path=b_inp,
                base_inp_path=main_inp,
                obs_bundle=obs,
                cli=self._solver(),
                work_dir=self.work_dir / f"v2_opt_cal_{branch}",
                params=args.get("params"),
                subcatchments=args.get("subcatchments"),
                bounds_override=_hydro_bounds(self.ws.contract),
                max_evals=int(args.get("max_evals", 100)),
            )
            updates = [{"subcatchment": sc, **vals} for sc, vals in per_sc.items()]
            res = self._dispatch("tune_hydro_batch", {"branch": branch, "updates": updates}, run_report)
            res["optimizer"] = meta
            return res

        if tool_name == "optimize_design_contract":
            branch = _resolve_branch(args.get("branch"))
            if branch not in self.ws.vcs.list_branches():
                self.ws.branch(branch, from_branch="main", overwrite=True)
            return self._optimize_design(branch, args, run_report)

        if tool_name in ("patch", "branch"):
            patches = list(args.get("patches", []))
            if tool_name == "branch":
                branch = self._branch_name(args["name"], writable=True)
                source = self._branch_name(args.get("from_branch", "main"))
                if branch == source:
                    return {"passed": False, "error": "分支名不得与来源相同。"}
                if not patches:
                    self.ws.branch(branch, from_branch=source, overwrite=True)
                    self.candidate_branch = branch
                    self.notes = ""
                    return {"branch": branch, "created_from": source, "passed": True}
                res = self._v2_apply_upsert(branch, patches, reset=True, from_branch=source)
                res.update(branch=branch, created_from=source)
            else:
                branch = _resolve_branch(args.get("branch"))
                res = self._v2_apply_upsert(branch, patches, reset=bool(args.get("reset", False)))
            if res["passed"] and args.get("auto_run", True):
                if self.task_spec["family"] == "hydrologic_calibration":
                    res["public_calib"] = self._public_calib(branch)
                else:
                    res["run_summary"] = self._run_summary(branch)
            return res

        if tool_name == "run":
            branch = _resolve_branch(args.get("branch"))
            return self._run_summary(branch, float(args.get("sample_every_sec", 60.0)))

        if tool_name == "sql":
            branch = _resolve_branch(args.get("branch"))
            rec = self._get_or_run_rec(branch)
            query = str(args["query"])
            rows = rec.sql(query)
            return {"row_count": len(rows), "rows": rows[:30]}

        if tool_name == "events":
            branch = _resolve_branch(args.get("branch"))
            rec = self._get_or_run_rec(branch)
            evs = rec.events(
                type=args.get("type"),
                node=args.get("node"),
                link=args.get("link"),
            )
            return {"events": [e.to_dict() for e in evs.all()[:20]]}

        if tool_name == "replay":
            branch = _resolve_branch(args.get("branch"))
            rec = self._get_or_run_rec(branch)
            win = rec.replay(
                start=float(args["start_sec"]),
                end=float(args["end_sec"]),
                nodes=args.get("nodes"),
                links=args.get("links"),
            )
            return {
                "steps_in_window": win.steps_in_window,
                "peak_flood": win.peak_flood(),
                "sample_node_records": win.node_records[:15],
            }

        if tool_name == "diff":
            a, b = self._branch_name(args["branch_a"]), self._branch_name(args["branch_b"])
            d = self.ws.diff(a, b)
            summary = d.summary_text()
            return {"summary": summary, "versions": [self.ws.vcs.version_id(n) for n in (a, b)]}

        if tool_name == "merge":
            tname = self._branch_name(args.get("target_name", "merged"), writable=True)
            sources = [self._branch_name(n) for n in args["branches"]]
            if tname in sources:
                return {"passed": False, "error": "合并目标不得覆盖来源分支。"}
            with SWMM_INPROC_LOCK:
                m = self.ws.merge(sources, target_name=tname)
            if m.passed:
                self.candidate_branch = tname
                self.notes = ""
            return {
                "target": tname,
                "passed": m.passed,
                "conflicts": m.conflicts,
                "base_version_id": m.base_version_id,
                "source_versions": {n: self.ws.vcs.version_id(n) for n in sources},
                "conflict_details": m.conflict_details,
                "dependencies": m.dependencies,
                "intent_checks": m.intent_checks,
                "interaction_reason": m.interaction_reason,
                "errors": m.compile_errors,
                "warnings": m.compile_warnings,
                "interaction": m.interaction,
                "interaction_ratio": m.interaction_ratio,
                "estimated_cost_cny": m.estimated_cost_cny,
            }

        if tool_name == "eval_public_calib":
            return self._public_calib(_resolve_branch(args.get("branch")))

        if tool_name in ("ci", "submit"):
            branch = _resolve_branch(args.get("branch"))
            notes = str(args.get("notes", ""))
            submit = tool_name == "submit"
            # 预演可不跑压力。提交独立重验当前版本，不读分支名缓存。
            result = self._run_ci_tool(branch, notes, run_stress=submit or bool(args.get("run_stress", True)))
            if not submit:
                return result
            self.candidate_branch = branch
            self.notes = notes
            if not result["passed"]:
                return {
                    "submitted": False,
                    "release_blocked": True,
                    **result,
                    "failed_gates": [g for g in result["gates"] if not g["passed"]],
                }
            self.submitted_version = result["version_id"]
            self.submitted = self.released = True
            return {"submitted": True, "released": True, "engineering_approved": False, **result}

        return {"error": f"Unknown tool {tool_name}"}

    def _get_or_run_rec(self, branch: str, sample_every_sec: float | None = None) -> Any:
        version = self.ws.vcs.version_id(branch)
        sec = self._sample_sec.get(version, 60.0) if sample_every_sec is None else sample_every_sec
        if not math.isfinite(sec) or sec < 0:
            raise ValueError("录像采样间隔必须是非负的有限秒数。")
        with SWMM_INPROC_LOCK:
            rec = self.ws.run(branch_name=branch, sample_every_sec=sec, reuse_runoff=True)
        self._sample_sec[version] = sec
        return rec

    def _run_summary(self, branch: str, sample_every_sec: float = 60.0) -> dict[str, Any]:
        rec = self._get_or_run_rec(branch, sample_every_sec)
        rpt = rec.rpt_metrics
        result = {
            "branch": branch,
            "sample_every_sec": self._sample_sec[self.ws.vcs.version_id(branch)],
            "total_flood_10e6_ltr": rpt.get("total_flood_10e6_ltr"),
            "routing_err_pct": rpt.get("routing_continuity_err_pct"),
            "node_floods": rpt.get("node_floods"),
        }
        result["routing_step_peaks"] = rec.top_flooding_nodes(limit=6)
        return result

    def _public_calib(self, branch: str) -> dict[str, Any]:
        obs = _public_observations(self.task_spec, self.root)
        snapshot = self.ws.vcs.version_path(self.ws.vcs.version_id(branch))
        with SWMM_INPROC_LOCK:
            return _eval_calib_bundle(snapshot, obs, self.work_dir / f"cal_{branch}", self._solver())

    def _run_ci_tool(self, branch: str, notes: str, run_stress: bool) -> dict[str, Any]:
        t0 = time.perf_counter()
        rules = self.rules
        if self._resolve().fingerprint != rules.fingerprint:
            raise RuntimeError("本局规则或输入已变化，需重新初始化。")
        required = list(rules.stress_scenarios)
        do_stress = bool(required) and run_stress
        criteria = {k: v for k, v in rules.acceptance.items() if "_ood_" not in k}
        is_calib = self.task_spec["family"] == "hydrologic_calibration"
        if is_calib:
            criteria["public_observations"] = _public_observations(self.task_spec, self.root)
        if not do_stress:
            criteria.pop("max_stress_worst_total_flood_10e6_ltr", None)
        with SWMM_INPROC_LOCK:
            report = self.ws.ci(
                branch=branch,
                notes=notes,
                budget_cny=rules.budget_cny,
                stress_scenarios=required if do_stress else None,
                stress_criteria=dict(rules.stress_criteria) if do_stress else None,
                acceptance_criteria=criteria,
                run_stress=do_stress,
                rules_fingerprint=rules.fingerprint,
            )
        errors: list[str] = list(report.stress_errors)
        rows = report.stress_results
        observed = [r.get("scenario_id") for r in rows]
        missing = Counter(required) - Counter(observed)
        unexpected = Counter(observed) - Counter(required)
        if missing or unexpected:
            errors.append(
                f"压力验收不完整，缺少 {list(missing.elements())}，重复或额外 {list(unexpected.elements())}。"
            )
        if not errors:
            for r in rows:
                if not r.get("passed"):
                    errors.append(
                        f"{r.get('scenario_id')} 压力未通过：{r.get('fail_reasons') or '缺少有效结果'}"
                    )

        public = None
        if is_calib:
            g2 = next((g for g in report.gates if g.gate_id.startswith("G2_")), None)
            if g2 is not None:
                public = g2.metrics.get("public_calib")
                errors.extend(g2.errors)
            if not public:
                errors.append("该版本缺少公开率定指标，不能提交。")

        passed = bool(report.passed) and not errors
        if passed:
            self.ws.vcs.assert_acceptance(branch, report, rules_fingerprint=rules.fingerprint)
        self.ci_time_sec += time.perf_counter() - t0
        worst = report.worst_case
        result = {
            "branch": branch,
            "passed": passed,
            "status": "pending_review" if missing else ("passed" if passed else "rejected"),
            "acceptance_errors": errors,
            "worst_case": None
            if not worst
            else {
                "scenario_id": worst.scenario_id,
                "total_flood_10e6_ltr": worst.total_flood_10e6_ltr,
                "cso_flood_10e6_ltr": worst.cso_flood_10e6_ltr,
                "worst_node": worst.worst_node,
            },
            "version_id": report.version_id,
            "acceptance_id": report.acceptance_id,
            "public_calib": public,
            "gates": [
                {
                    "gate_id": g.gate_id,
                    "passed": g.passed,
                    "errors": g.errors,
                    "codes": g.codes,
                    "warnings": g.warnings[:2],
                }
                for g in report.gates
            ],
            "stress": [
                {k: r.get(k) for k in ("scenario_id", "passed", "total_flood_10e6_ltr", "fail_reasons")}
                for r in rows
            ],
            "coverage_statement": report.coverage_statement,
        }
        # 绑定本次检查的反馈和验收记录。
        result["public_check_id"] = digest_json(result)
        self.checks.append({"result": result, "record": report.acceptance_record})
        return result

    def export_candidate_inp(self) -> Path:
        version = self.submitted_version or self.ws.vcs.version_id(self.candidate_branch)
        return self.ws.vcs.version_path(version)
