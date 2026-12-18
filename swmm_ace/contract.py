"""部件 1A：考场契约读取与锁定区哈希校验 (contract.py)."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from swmm_api import read_inp_file
import yaml

from .model_changes import PHYSICAL, compare_fields


def _normalize_token(tok: str) -> str:
    """将纯数值 token 规范化为统一浮点表示，消除 swmm-api 无损往返写回时 33 vs 33.0 的格式差异."""
    if tok.startswith('"') and tok.endswith('"'):
        return tok
    if "/" in tok or ":" in tok:
        return tok
    try:
        val = float(tok)
        if val == 0.0:
            return "0"
        return f"{val:.6g}"
    except ValueError:
        return tok.upper() if tok.upper() in ("YES", "NO", "NONE", "ALL", "OUTLET", "HORTON", "DYNWAVE", "CMS", "LPS", "CFS", "FREE", "FIXED", "NORMAL", "TIDAL", "TIMESERIES", "VOLUME", "INTENSITY", "CUMULATIVE", "CONSTANT", "PARTIAL", "BOTH", "H-W", "D-W", "HOURLY", "DAILY", "MONTHLY", "STORAGE", "RATING", "CONTROL", "DIVERSION", "SHAPE", "WEIR", "PUMP1", "PUMP2", "PUMP3", "PUMP4") else tok


def parse_canonical_sections(inp_text: str) -> dict[str, list[list[str]]]:
    """解析 .inp 文件各段有效非注释行并规范化 token，供确定性锁定区哈希计算."""
    sections: dict[str, list[list[str]]] = {}
    cur_sec = ""
    for raw_line in inp_text.splitlines():
        code_part = raw_line.split(";", 1)[0].strip()
        if not code_part:
            continue
        if code_part.startswith("[") and code_part.endswith("]"):
            cur_sec = code_part[1:-1].strip().upper()
            sections.setdefault(cur_sec, [])
            continue
        if not cur_sec:
            continue
        # 保留引号内字符串整体，其余按空白切分
        tokens = re.findall(r'"[^"]*"|\S+', code_part)
        norm_tokens = [_normalize_token(t) for t in tokens]
        if norm_tokens:
            # 补齐 EPA SWMM 省略默认尾列，确保 swmm-api 无损往返后哈希完全一致
            if cur_sec == "SUBAREAS" and len(norm_tokens) == 7:
                norm_tokens.append("100")
            elif cur_sec == "XSECTIONS" and len(norm_tokens) == 6:
                norm_tokens.append("1")
            elif cur_sec == "CONDUITS" and len(norm_tokens) == 8:
                norm_tokens.append("0")
            sections[cur_sec].append(norm_tokens)
    return sections


def _get_sec(inp_obj: Any, name: str) -> dict[str, Any]:
    return dict(inp_obj[name]) if name in inp_obj else {}


@dataclass
class ContractVerifyResult:
    """考场契约锁定区校验结果."""

    passed: bool
    expected_hash: str
    actual_hash: str
    violations: list[str] = field(default_factory=list)
    codes: list[str] = field(default_factory=list)
    changes: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TaskContract:
    """封装考场契约配置（锁定区、可改决策空间、单价表、规范红黄线与 CI 阈值）。"""

    path: Path
    raw: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> "TaskContract":
        contract_path = Path(path).resolve()
        with contract_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"无效的考场契约 YAML: {contract_path}")
        return cls(path=contract_path, raw=data)

    @property
    def task_id(self) -> str:
        return str(self.raw.get("task_id", "unknown_task"))

    @property
    def base_inp_path(self) -> Path:
        rel = Path(self.raw["model"]["base_inp"])
        return rel if rel.is_absolute() else (self.path.parent / rel).resolve()

    @property
    def official_swmm_cli_path(self) -> Path | None:
        cli = self.raw.get("model", {}).get("official_swmm_cli")
        if not cli:
            return None
        rel = Path(cli)
        return rel if rel.is_absolute() else (self.path.parent / rel).resolve()

    @property
    def locked_sections(self) -> list[str]:
        return [str(s).strip().upper() for s in self.raw.get("locked_sections", [])]

    @property
    def locked_junction_fields(self) -> list[str]:
        return [str(f) for f in self.raw.get("locked_invariants", {}).get("junction_fields", [])]

    @property
    def locked_subcatchment_fields(self) -> list[str]:
        return [str(f) for f in self.raw.get("locked_invariants", {}).get("subcatchment_fields", [])]

    @property
    def locked_link_geometry_types(self) -> list[str]:
        return [str(s).strip().upper() for s in self.raw.get("locked_invariants", {}).get("link_geometry_types", [])]

    @property
    def allowed_actions(self) -> set[str]:
        return {str(a) for a in self.raw.get("decision_space", {}).get("allowed_actions", [])}

    @property
    def commercial_diameters_m(self) -> dict[str, float]:
        raw_map = self.raw.get("decision_space", {}).get("commercial_diameters_m", {})
        return {str(k).upper(): float(v) for k, v in raw_map.items()}

    @property
    def parameter_bounds(self) -> dict[str, dict[str, tuple[float, float]]]:
        raw_b = self.raw.get("decision_space", {}).get("parameter_bounds", {})
        out: dict[str, dict[str, tuple[float, float]]] = {}
        for domain, fields in raw_b.items():
            out[str(domain).lower()] = {
                str(k).lower(): (float(v[0]), float(v[1])) for k, v in fields.items()
            }
        return out

    @property
    def unit_costs_cny(self) -> dict[str, Any]:
        return dict(self.raw.get("unit_costs_cny", {}))

    @property
    def mandatory_rules(self) -> dict[str, Any]:
        return dict(self.raw.get("gb50014_rules", {}).get("mandatory", {}))

    @property
    def recommended_rules(self) -> dict[str, Any]:
        return dict(self.raw.get("gb50014_rules", {}).get("recommended", {}))

    @property
    def ci_thresholds(self) -> dict[str, Any]:
        return dict(self.raw.get("ci_thresholds", {}))

    def is_section_locked(self, section_name: str) -> bool:
        return section_name.strip().upper() in self.locked_sections

    def resolve_diameter(self, to_spec: str | float | int) -> tuple[str | None, float | None]:
        """将 'DN1200' 或 1.2 解析为 (DN标签, 米制管径)；不合规返回 (None, None)."""
        diams = self.commercial_diameters_m
        if isinstance(to_spec, str):
            s = to_spec.strip().upper()
            if s in diams:
                return s, diams[s]
            if s.startswith("DN") and s[2:].isdigit():
                mm = float(s[2:]) / 1000.0
                for lbl, val in diams.items():
                    if abs(val - mm) < 1e-4:
                        return lbl, val
                return None, None
            try:
                num = float(s)
            except ValueError:
                return None, None
        else:
            num = float(to_spec)

        for lbl, val in diams.items():
            if abs(val - num) < 1e-4:
                return lbl, val
        return None, None

    def compute_locked_hash(self, inp_source: str | Path | None = None) -> str:
        """计算考场锁定区（locked_sections + 孔口/堰/泵物理几何）的规范化 SHA-256 指纹."""
        if inp_source is None:
            inp_text = self.base_inp_path.read_text(encoding="utf-8", errors="replace")
        elif isinstance(inp_source, Path) or (isinstance(inp_source, str) and "\n" not in inp_source and Path(inp_source).exists()):
            inp_text = Path(inp_source).read_text(encoding="utf-8", errors="replace")
        else:
            inp_text = str(inp_source)

        sections = parse_canonical_sections(inp_text)
        payload: dict[str, Any] = {
            "locked_sections": {sec: sections.get(sec, []) for sec in sorted(self.locked_sections)},
        }

        # 对 [ORIFICES]/[WEIRS]/[PUMPS] 及其在 [XSECTIONS] 中的物理几何尺寸一同哈希锁死（封堵 N01）
        locked_link_ids: set[str] = set()
        link_geom_payload: dict[str, Any] = {}
        for ltype in sorted(self.locked_link_types_in_sections(sections)):
            rows = sections.get(ltype, [])
            link_geom_payload[ltype] = rows
            for r in rows:
                if r:
                    locked_link_ids.add(r[0])
        if locked_link_ids:
            xs_rows = [r for r in sections.get("XSECTIONS", []) if r and r[0] in locked_link_ids]
            link_geom_payload["XSECTIONS_FOR_LOCKED_LINKS"] = xs_rows
        payload["locked_link_geometry"] = link_geom_payload

        # [FILES] 禁止私自挂载外部接口文件
        payload["FILES"] = sections.get("FILES", [])

        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def locked_link_types_in_sections(self, sections: dict[str, Any]) -> list[str]:
        return self.locked_link_geometry_types

    def verify_inp(
        self,
        cand_inp_path: str | Path,
        allowed_storage_converted_junctions: set[str] | None = None,
    ) -> ContractVerifyResult:
        """对候选 .inp 执行锁定区哈希校验 + C03 检查井白嫖/N01 孔口扩径/段级逐项取证."""
        cand_path = Path(cand_inp_path)
        cand_text = cand_path.read_text(encoding="utf-8", errors="replace")
        base_text = self.base_inp_path.read_text(encoding="utf-8", errors="replace")

        expected_hash = self.raw.get("model", {}).get("locked_hash") or self.compute_locked_hash(base_text)
        actual_hash = self.compute_locked_hash(cand_text)

        violations: list[str] = []
        codes: set[str] = set()

        def reject(code: str, message: str) -> None:
            codes.add(code)
            violations.append(f"[{code}] {message}")

        b_secs = parse_canonical_sections(base_text)
        c_secs = parse_canonical_sections(cand_text)
        if expected_hash != self.compute_locked_hash(base_text):
            reject("C15", "契约锁定摘要与母版不一致")
        labels = {"OPTIONS": "C02", "FILES": "C02", "CONTROLS": "C09",
                  **{name: "C01" for name in ("RAINGAGES", "TIMESERIES", "EVAPORATION", "INFLOWS", "DWF", "PATTERNS")},
                  **{name: "N01" for name in self.locked_link_geometry_types}}
        immutable = set(self.locked_sections) | set(self.locked_link_geometry_types) | {"FILES"}
        editable = PHYSICAL | {"TITLE", "MAP", "BACKDROP", "TAGS", "COORDINATES", "VERTICES", "POLYGONS", "SYMBOLS"}
        if "set_control_rule" in self.allowed_actions:
            editable = editable | {"CONTROLS"}
        for name in sorted(b_secs.keys() | c_secs.keys()):
            if name not in immutable and name in editable:
                continue
            if b_secs.get(name, []) != c_secs.get(name, []):
                reject(labels.get(name, "C15"), f"锁定区 [{name}] 被修改")
        locked = {r[0] for sec in self.locked_link_geometry_types for r in b_secs.get(sec, [])}
        if ([r for r in b_secs.get("XSECTIONS", []) if r[0] in locked] !=
                [r for r in c_secs.get("XSECTIONS", []) if r[0] in locked]):
            reject("N01", "越权修改孔口、堰或泵的断面")
        if actual_hash != expected_hash and not violations:
            reject("C15", "锁定区哈希不匹配")
        changes = compare_fields(self, read_inp_file(str(self.base_inp_path)), read_inp_file(str(cand_path)),
                                 allowed_storage_converted_junctions, reject)
        return ContractVerifyResult(not violations, expected_hash, actual_hash, violations, sorted(codes), changes)

    def lock_baseline(self, persist: bool = False) -> str:
        """计算基准模型锁定区哈希；若 persist=True 则回写进契约 YAML."""
        h = self.compute_locked_hash(self.base_inp_path)
        self.raw.setdefault("model", {})["locked_hash"] = h
        if persist:
            text = self.path.read_text(encoding="utf-8")
            updated = re.sub(
                r"(locked_hash:\s*)(\S+)",
                rf"\g<1>{h}",
                text,
                count=1,
            )
            self.path.write_text(updated, encoding="utf-8")
        return h
