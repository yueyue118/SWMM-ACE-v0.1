"""部件 5：Markdown 改造 PR 报告生成与官方原版 EPA SWMM 复算证据包签发 (release.py)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any
from uuid import uuid4

from .ci import CIReport
from .contract import TaskContract
from .engine import parse_rpt_summary
from .provenance import digest_json, sha256_file, write_json
from .vcs import Branch, DiffReport, HydraulicVCS


def _detect_official_swmm_version(rpt_path: Path) -> str:
    if not rpt_path.exists():
        return "unknown"
    head = rpt_path.read_text(encoding="utf-8", errors="replace")[:1500]
    m = re.search(r"EPA STORM WATER MANAGEMENT MODEL\s*-\s*([^\r\n]+)", head)
    return m.group(1).strip() if m else "unknown"


@dataclass
class PullRequest:
    """改造变更申请（PR），支持人类工程师审阅、批注、打回与批准."""

    pr_id: str
    branch_name: str
    pr_dir: Path
    pr_md_path: Path
    meta_path: Path
    notes: str
    diff_report: DiffReport
    ci_report: CIReport
    branch_meta: dict[str, Any]
    status: str = "pending_review"  # pending_review | approved | changes_requested
    reviews: list[dict[str, str]] = field(default_factory=list)
    _vcs: HydraulicVCS | None = field(default=None, repr=False)
    _review_digest: str = field(default="", init=False, repr=False)

    @property
    def version_id(self) -> str:
        return self.branch_meta["version_id"]

    @property
    def acceptance_id(self) -> str:
        return self.ci_report.acceptance_id

    def _state_digest(self) -> str:
        return digest_json([self.pr_id, self.branch_name, self.version_id, self.acceptance_id,
                            self.notes, self.status, self.reviews, self.branch_meta, asdict(self.diff_report),
                            sha256_file(self.meta_path), sha256_file(self.pr_md_path)])

    def assert_current(self) -> None:
        if not self._vcs or self._state_digest() != self._review_digest:
            raise RuntimeError("审查单或审批记录已变化，请重新审查")
        self._vcs.assert_acceptance(self.branch_name, self.ci_report)

    @property
    def markdown(self) -> str:
        return self.pr_md_path.read_text(encoding="utf-8")

    def _save_and_rerender(self) -> None:
        payload = {
            "pr_id": self.pr_id,
            "branch_name": self.branch_name,
            "version_id": self.version_id,
            "acceptance_id": self.acceptance_id,
            "status": self.status,
            "notes": self.notes,
            "ci_passed": self.ci_report.passed,
            "estimated_cost_cny": self.branch_meta.get("estimated_cost_cny", 0.0),
            "reviews": self.reviews,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        rendered = render_pr_markdown(
            pr_id=self.pr_id,
            branch_name=self.branch_name,
            status=self.status,
            notes=self.notes,
            branch_meta=self.branch_meta,
            diff_report=self.diff_report,
            ci_report=self.ci_report,
            reviews=self.reviews,
        )
        self.pr_md_path.write_text(rendered, encoding="utf-8")
        self._review_digest = self._state_digest()

    def approve(self, reviewer: str, comments: str = "同意按此方案进入官方复算发布。") -> "PullRequest":
        self.assert_current()
        if not self.ci_report.passed or not reviewer.strip():
            raise RuntimeError("审批需要通过验收和明确的审查人")
        self.status = "approved"
        self.reviews.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "reviewer": reviewer,
                "decision": "APPROVED",
                "version_id": self.version_id,
                "acceptance_id": self.acceptance_id,
                "comments": comments,
            }
        )
        self._save_and_rerender()
        return self

    def request_changes(self, reviewer: str, comments: str) -> "PullRequest":
        self.assert_current()
        self.status = "changes_requested"
        self.reviews.append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "reviewer": reviewer,
                "decision": "CHANGES_REQUESTED",
                "version_id": self.version_id,
                "acceptance_id": self.acceptance_id,
                "comments": comments,
            }
        )
        self._save_and_rerender()
        return self


@dataclass
class ReleasePackage:
    """官方原版 EPA SWMM 复算证据包与归档清单."""

    release_id: str
    release_dir: Path
    inp_path: Path
    rpt_path: Path
    out_path: Path
    evidence_path: Path
    pr_report_path: Path
    evidence: dict[str, Any]
    official_metrics: dict[str, Any]
    elapsed_ms: float = 0.0


def render_pr_markdown(
    pr_id: str,
    branch_name: str,
    status: str,
    notes: str,
    branch_meta: dict[str, Any],
    diff_report: DiffReport,
    ci_report: CIReport,
    reviews: list[dict[str, str]] | None = None,
) -> str:
    """生成人类注册工程师一眼看懂的 Markdown 改造 PR 审图单."""
    status_badge = {
        "pending_review": "🟡 待工程师审图 (PENDING REVIEW)",
        "approved": "🟢 已批准发布 (APPROVED)",
        "changes_requested": "🔴 退回修改 (CHANGES REQUESTED)",
    }.get(status, status)
    ci_badge = "✅ ALL GREEN (通过)" if ci_report.passed else "❌ RED LIGHT (未通过)"

    patches = branch_meta.get("patches", [])
    warnings = branch_meta.get("warnings", [])
    side_effects = branch_meta.get("side_effects", [])
    est_cost = float(branch_meta.get("estimated_cost_cny", 0.0))

    lines: list[str] = [
        f"# 城市排水管网工程改造变更申请单（PR: `{pr_id}`）",
        "",
        "| 审图要素 | 详情 |",
        "| :--- | :--- |",
        f"| **目标分支 / 谱系** | `{branch_name}` ← `{branch_meta.get('parents') or [branch_meta.get('parent')]}` |",
        f"| **模型版本** | `{ci_report.version_id}` |",
        f"| **验收记录** | `{ci_report.acceptance_id}` |",
        f"| **审批状态** | {status_badge} |",
        f"| **Level 3 物理 CI 裁决** | {ci_badge}（耗时 `{ci_report.elapsed_ms:.1f} ms`） |",
        f"| **核定工程造价** | **`{est_cost:,.2f}` 元** |",
        f"| **生成时间** | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |",
        "",
        "---",
        "",
        "## 1. 工程改造动作清单（Patch Manifest）",
        "",
    ]
    if patches:
        for idx, p in enumerate(patches, 1):
            lines.append(f"{idx}. `{p}`")
    else:
        lines.append("- （无补丁动作）")

    proof = branch_meta.get("merge_proof")
    if proof:
        lines.extend(["", "### 共同祖先与工程意图复核", "",
                      f"共同祖先 `{proof['base_version_id']}`",
                      "", "| 来源分支 | 冻结版本 | 相对祖先变更的字段 |", "|---|---|---|"])
        for source, vid in proof["sources"].items():
            fields = "、".join(proof["deltas"][source]) or "无变化"
            lines.append(f"| {source} | {vid} | {fields} |")
        lines.extend(["", "| 导出复核项 | 目标 | 实得 | 单位 |", "|---|---:|---:|---|"])
        for row in branch_meta["intent_checks"]:
            if row["unit"]:
                lines.append(f"| {row['key']} | {row['expected']:.8g} | {row['actual']:.8g} | {row['unit']} |")
        for dep in proof["dependencies"]:
            if dep["kind"] in ("joint", "private_curve"):
                lines.append("\n关联对象 " + " → ".join(dep["path"]))
        if proof["interaction_reason"]:
            lines.append("\n" + proof["interaction_reason"])

    # 上下游连锁影响摘要
    cascading = [
        e for e in side_effects
        if e.get("type") in ("node_invert_drop", "upstream_drop_step", "downstream_slope_shift", "junction_converted_to_storage")
    ]
    if cascading:
        lines.extend(["", "### 施工与水力连锁影响提示", ""])
        for item in cascading:
            if item["type"] == "node_invert_drop":
                lines.append(
                    f"- 节点 `{item['node']}` 管底下降 `{item['invert_drop_m']} m`（`{item['old_elevation_m']} -> {item['new_elevation_m']} m`，地面标高保持 `{item['ground_elevation_preserved_m']} m`）"
                )
            elif item["type"] == "upstream_drop_step":
                lines.append(f"- {item['detail']}")
            elif item["type"] == "downstream_slope_shift":
                lines.append(f"- {item['detail']}")
            elif item["type"] == "junction_converted_to_storage":
                lines.append(
                    f"- 节点 `{item['node']}` 原地改建为地下调蓄池（新增 `{item['added_volume_m3']} m³`，等效面积 `{item['equivalent_area_m2']} m²`）"
                )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. 改造前后水力核心指标对比（`main` vs `" + branch_name + "`）",
            "",
            "| 对比指标 | 现状基准 (`main`) | 改造后 (`" + branch_name + "`) | 变化幅度 |",
            "| :--- | :---: | :---: | :---: |",
            f"| 全网节点总溢流 (`10⁶ L`) | `{diff_report.total_flood_a_10e6_ltr:.3f}` | **`{diff_report.total_flood_b_10e6_ltr:.3f}`** | `{diff_report.total_flood_delta_10e6_ltr:+.3f}` |",
            f"| 管网汇流连续性误差 (`%`) | `{diff_report.routing_err_a_pct:.3f}%` | `{diff_report.routing_err_b_pct:.3f}%` | `{diff_report.routing_err_b_pct - diff_report.routing_err_a_pct:+.3f}%` |",
            f"| 工程造价 (`元`) | `0` | **`{diff_report.cost_b_cny:,.0f}`** | `+{diff_report.cost_delta_cny:,.0f}` |",
            "",
            "### 重点节点溢流与演算步长真峰值对比",
            "",
            "| 节点 | 改造前溢流 (`10⁶ L`) | 改造后溢流 (`10⁶ L`) | 演算步真峰值变化 (`CMS`) | 首次溢流时刻偏移 |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for nd in diff_report.node_diffs[:10]:
        if nd.vol_a_10e6_ltr <= 1e-4 and nd.vol_b_10e6_ltr <= 1e-4:
            continue
        onset_str = (
            f"`{nd.onset_shift_sec:+.0f} s`"
            if nd.onset_shift_sec is not None
            else ("🟢 **消除溢流**" if nd.onset_a_sec is not None and nd.onset_b_sec is None else "🔴 **新增溢流**" if nd.onset_a_sec is None and nd.onset_b_sec is not None else "—")
        )
        lines.append(
            f"| `{nd.node}` | `{nd.vol_a_10e6_ltr:.3f}` | `{nd.vol_b_10e6_ltr:.3f}` (`{nd.vol_delta_10e6_ltr:+.3f}`) | `{nd.true_peak_a_cms:.3f} → {nd.true_peak_b_cms:.3f}` (`{nd.true_peak_delta_cms:+.3f}`) | {onset_str} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Level 3 五道物理防作弊 CI 核查单",
            "",
            "| 门禁 | 核查项 | 结果 | 关键实测摘要 |",
            "| :--- | :--- | :---: | :--- |",
        ]
    )
    for g in ci_report.gates:
        tag = "🟢 PASS" if g.passed else "🔴 FAIL"
        detail = "; ".join(g.errors) if g.errors else ("; ".join(g.warnings[:2]) if g.warnings else "各项指标正常")
        lines.append(f"| `{g.gate_id}` | {g.title} | **{tag}** | {detail} |")

    for error in ci_report.stress_errors:
        lines.append(f"- 压力验收失败　{error}")
    if ci_report.stress_results:
        lines.extend(
            [
                "",
                "### 并发压力测试实测记录",
                "",
                f"> {ci_report.coverage_statement}",
                "",
                "| 压力情景 | 描述 | 裁决 | 全网溢流 (`10⁶ L`) | CSO 溢流和 (`10⁶ L`) | 最惨节点 |",
                "| :--- | :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for sr in ci_report.stress_results:
            st = "🟢 PASS" if sr["passed"] else "🔴 FAIL"
            if sr.get("total_flood_10e6_ltr") is None:
                message = " / ".join(sr.get("fail_reasons", []))
                lines.append(f"| `{sr['scenario_id']}` | {message} | {st} | — | — | — |")
                continue
            lines.append(
                f"| `{sr['scenario_id']}` | {sr['description']} | {st} | `{sr['total_flood_10e6_ltr']:.3f}` | `{sr['cso_flood_10e6_ltr']:.3f}` | `{sr['worst_node']}` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. GB 50014 规范偏离与工程理由说明",
            "",
        ]
    )
    if warnings:
        lines.append("**规范标黄提示（推荐条款偏离）：**")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")
    else:
        lines.append("- 未触发规范推荐条款黄线预警。")
        lines.append("")

    lines.extend(
        [
            f"**AI / 设计方工程说明（`notes`）：**\n> {notes.strip() if notes.strip() else '（未填写说明）'}",
            "",
            "---",
            "",
            "## 5. 注册工程师人工审批意见区",
            "",
        ]
    )
    if reviews:
        for rv in reviews:
            lines.append(f"- **[{rv['decision']}]** `{rv['timestamp']}` · 审图人：**{rv['reviewer']}** — {rv['comments']}")
    else:
        lines.extend(
            [
                "- [ ] 同意按本 PR 方案签发官方复算证据包",
                "- [ ] 需补充修改意见（请填写批注）：`________________________________________`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


class PRReleaseManager:
    """部件 5 主控制器：统筹 PR 生成、工程师审批留痕与官方原版 EPA SWMM 复算签发."""

    def __init__(self, contract: TaskContract, vcs: HydraulicVCS) -> None:
        self.contract = contract
        self.vcs = vcs
        self.prs_dir = self.vcs.workspace_dir / "prs"
        self.releases_dir = self.vcs.workspace_dir / "releases"
        self.prs_dir.mkdir(parents=True, exist_ok=True)
        self.releases_dir.mkdir(parents=True, exist_ok=True)

    def create_pull_request(
        self,
        branch: str | Branch,
        notes: str = "",
        ci_report: CIReport | None = None,
        budget_cny: float | None = None,
        stress_budget: int = 8,
        acceptance_criteria: dict[str, Any] | None = None,
        run_stress: bool = True,
        stress_scenarios: list[str] | None = None,
        stress_criteria: dict[str, Any] | None = None,
        rules_fingerprint: str = "",
    ) -> PullRequest:
        bname = branch.name if isinstance(branch, Branch) else branch
        meta = self.vcs._get_branch_meta(bname)
        diff_rep = self.vcs.diff(self.vcs.base_branch, bname)
        requested = dict(budget_cny=budget_cny, stress_budget=stress_budget,
                         acceptance_criteria=acceptance_criteria, run_stress=run_stress,
                         stress_scenarios=stress_scenarios, stress_criteria=stress_criteria)
        if ci_report is None:
            ci_report = self.vcs.run_ci(bname, notes=notes, rules_fingerprint=rules_fingerprint, **requested)
        else:
            self.vcs.assert_acceptance(bname, ci_report, rules_fingerprint=rules_fingerprint or None)
            recorded = ci_report.acceptance_record["options"]
            if any(v is not None and recorded[k] != v for k, v in requested.items()):
                raise RuntimeError("指定验收条件与原记录不一致，请重新验收")
            if notes and notes != recorded["notes"]:
                raise RuntimeError("工程说明已变化，请重新验收")
            notes = recorded["notes"]
        if meta["version_id"] != ci_report.version_id:
            raise RuntimeError("审查期间候选版本已变化")
        pr_id = f"PR_{bname}_{uuid4().hex[:12]}"
        pr_dir = self.prs_dir / pr_id
        pr_dir.mkdir(parents=True, exist_ok=True)
        pr_md_path = pr_dir / "PR_REPORT.md"
        meta_path = pr_dir / "pr_meta.json"

        pr = PullRequest(
            pr_id=pr_id,
            branch_name=bname,
            pr_dir=pr_dir,
            pr_md_path=pr_md_path,
            meta_path=meta_path,
            notes=notes,
            diff_report=diff_rep,
            ci_report=deepcopy(ci_report),
            branch_meta=deepcopy(meta),
            _vcs=self.vcs,
        )
        pr._save_and_rerender()
        return pr

    def release(
        self,
        pr_or_branch: PullRequest | Branch | str,
        release_dir: str | Path | None = None,
        require_approval: bool = False,
        official_cli_path: str | Path | None = None,
        notes: str = "",
    ) -> ReleasePackage:
        """导出标准 .inp 并强制调用未修改官方原版 EPA SWMM 复算，签发可独立核验的证据包."""
        t0 = time.perf_counter()
        if isinstance(pr_or_branch, PullRequest):
            pr = pr_or_branch
        else:
            pr = self.create_pull_request(pr_or_branch, notes=notes)

        if not pr.ci_report.passed:
            raise RuntimeError(f"PR {pr.pr_id} 未通过 Level 3 CI 防作弊门禁，禁止正式发布")
        pr.assert_current()
        self.vcs.assert_acceptance(pr.branch_name, pr.ci_report)
        if pr.status == "changes_requested" or (require_approval and pr.status != "approved"):
            raise RuntimeError(f"PR {pr.pr_id} 当前状态为 {pr.status!r}，必须由工程师 approve() 后才可发布")

        cli_exe = Path(official_cli_path).resolve() if official_cli_path else self.contract.official_swmm_cli_path
        if cli_exe is None or not cli_exe.exists():
            raise FileNotFoundError(f"找不到官方原版 EPA SWMM CLI 可执行文件: {cli_exe}")
        for name, expected in pr.ci_report.acceptance_record["runtime"]["official_solver"].items():
            binary = cli_exe if name.lower().endswith(".exe") else cli_exe.with_name(name)
            if sha256_file(binary) != expected:
                raise RuntimeError("官方求解器已更换，请重新验收")

        rel_id = f"REL_{pr.branch_name}_{uuid4().hex[:12]}"
        rel_dir = Path(release_dir).resolve() if release_dir else (self.releases_dir / rel_id)
        rel_dir.mkdir(parents=True, exist_ok=True)
        if any(rel_dir.iterdir()):
            raise FileExistsError("发布目录非空，请使用新的证据目录")

        src_inp = self.vcs.version_path(pr.version_id)
        dst_inp = rel_dir / "model.inp"
        shutil.copyfile(src_inp, dst_inp)
        shutil.copyfile(self.contract.base_inp_path, rel_dir / "baseline.inp")
        shutil.copyfile(self.contract.path, rel_dir / "contract.yaml")
        shutil.copyfile(pr.meta_path, rel_dir / "pr_meta.json")
        write_json(rel_dir / "version.json", self.vcs.version_record(pr.version_id))
        acceptance = pr.ci_report.acceptance_record
        write_json(rel_dir / "acceptance.json", acceptance)
        if pr.branch_meta.get("merge_proof"):
            parents = list(pr.branch_meta["parent_version_ids"])
            graph = {}
            while parents:
                vid = parents.pop()
                if vid in graph:
                    continue
                graph[vid] = self.vcs.version_record(vid)
                parents.extend(graph[vid]["parent_version_ids"])
            write_json(rel_dir / "merge_history.json", graph)
        if acceptance["weakness_rules_path"]:
            shutil.copyfile(acceptance["weakness_rules_path"], rel_dir / "weakness_rules.json")
        if sha256_file(dst_inp) != acceptance["inp_sha256"]:
            raise RuntimeError("发布模型与已验收版本不一致")

        # 导出工程审批 PR 报告与分支谱系快照
        pr_out = rel_dir / "PR_REPORT.md"
        shutil.copyfile(pr.pr_md_path, pr_out)
        lineage_out = rel_dir / "lineage.json"
        lineage_payload = {
            "task_id": self.contract.task_id,
            "branch": pr.branch_name,
            "branch_meta": pr.branch_meta,
            "version_id": pr.version_id,
            "acceptance_id": pr.acceptance_id,
            "pr_id": pr.pr_id,
            "pr_status": pr.status,
            "reviews": pr.reviews,
        }
        lineage_out.write_text(json.dumps(lineage_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        # 强制调用未修改官方原版 runswmm.exe 复算
        off_rpt = rel_dir / "official.rpt"
        off_out = rel_dir / "official.out"
        proc = subprocess.run(
            [str(cli_exe), str(dst_inp), str(off_rpt), str(off_out)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"官方 runswmm.exe 复算失败 (code={proc.returncode}): {proc.stderr or proc.stdout}")

        off_metrics = parse_rpt_summary(off_rpt)
        if off_metrics.get("has_error"):
            raise RuntimeError(f"官方复算 RPT 存在错误: {off_metrics.get('error_lines')}")

        pr.assert_current()
        evidence = {
            "schema_version": "swmm_ace.evidence.v2",
            "version_id": pr.version_id,
            "acceptance_id": pr.acceptance_id,
            "approval_required": require_approval,
            "files": {p.name: sha256_file(p) for p in sorted(rel_dir.iterdir()) if p.is_file()},
            "solver_libraries": {p.name: sha256_file(p) for p in sorted(cli_exe.parent.glob("*.dll"))},
            "release_id": rel_id,
            "released_at": datetime.now().isoformat(timespec="seconds"),
            "task_id": self.contract.task_id,
            "branch": pr.branch_name,
            "pr_id": pr.pr_id,
            "pr_status": pr.status,
            "ci_passed": pr.ci_report.passed,
            "estimated_cost_cny": pr.branch_meta.get("estimated_cost_cny", 0.0),
            "contract_locked_hash": self.contract.compute_locked_hash(dst_inp),
            "official_cli_name": cli_exe.name,
            "official_swmm_version": _detect_official_swmm_version(off_rpt),
            "official_cli_sha256": sha256_file(cli_exe),
            "inp_file": dst_inp.name,
            "inp_sha256": sha256_file(dst_inp),
            "official_rpt_file": off_rpt.name,
            "official_rpt_sha256": sha256_file(off_rpt),
            "official_out_file": off_out.name,
            "official_out_sha256": sha256_file(off_out),
            "lineage_file": lineage_out.name,
            "lineage_sha256": sha256_file(lineage_out),
            "pr_report_file": pr_out.name,
            "official_metrics": {
                "runoff_continuity_err_pct": off_metrics["runoff_continuity_err_pct"],
                "routing_continuity_err_pct": off_metrics["routing_continuity_err_pct"],
                "total_flood_10e6_ltr": off_metrics["total_flood_10e6_ltr"],
                "external_outflow_10e6_ltr": off_metrics["external_outflow_10e6_ltr"],
            },
            "ci_gates_summary": [
                {"gate_id": g.gate_id, "passed": g.passed} for g in pr.ci_report.gates
            ],
            "stress_coverage": pr.ci_report.coverage_statement,
        }
        ev_path = rel_dir / "evidence.json"
        write_json(ev_path, evidence)

        return ReleasePackage(
            release_id=rel_id,
            release_dir=rel_dir,
            inp_path=dst_inp,
            rpt_path=off_rpt,
            out_path=off_out,
            evidence_path=ev_path,
            pr_report_path=pr_out,
            evidence=evidence,
            official_metrics=off_metrics,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
