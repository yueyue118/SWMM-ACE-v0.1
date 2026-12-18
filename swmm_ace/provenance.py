"""Version and acceptance fingerprints shared by the workspace and release workflow."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

from swmm.toolkit import solver


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      default=str, allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    temp = path.with_name(f".{uuid4().hex}.tmp")
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, data: Any) -> None:
    atomic_write(path, json.dumps(data, indent=2, ensure_ascii=False, default=str,
                                  allow_nan=False).encode("utf-8"))


def solver_identity() -> dict[str, Any]:
    return {
        "pyswmm": version("pyswmm"),
        "swmm_toolkit": version("swmm-toolkit"),
        "engine": solver.swmm_get_version(),
        "binary_sha256": sha256_file(Path(solver._solver.__file__)),
    }


def external_inputs(inp: Path, source_dir: Path) -> dict[str, str]:
    """Fingerprint referenced weather and interface files, including quoted paths."""
    files = {}
    section = ""
    for raw in inp.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split(";", 1)[0].strip()
        if line.startswith("["):
            section = line.upper()
        tokens = re.findall(r'"[^"]+"|\S+', line)
        if len(tokens) < 2:
            continue
        if section == "[FILES]" and tokens[0].upper() == "USE":
            name = tokens[-1]
        elif section in {"[RAINGAGES]", "[TIMESERIES]", "[TEMPERATURE]", "[EVAPORATION]", "[WINDSPEED]"}:
            keys = [s.upper() for s in tokens[:-1]]
            if "FILE" not in keys:
                continue
            name = tokens[keys.index("FILE") + 1]
        else:
            continue
        path = (source_dir / name.strip('"')).resolve()
        files[str(path)] = sha256_file(path)
    return files


def ci_results(report: Any) -> dict[str, Any]:
    """Only serialize the underlying verdict. The binding cannot include itself."""
    return {
        "passed": report.passed,
        "gates": [asdict(gate) for gate in report.gates],
        "stress_results": report.stress_results,
        "stress_errors": report.stress_errors,
        "worst_case": asdict(report.worst_case) if report.worst_case else None,
        "coverage_statement": report.coverage_statement,
        "elapsed_ms": report.elapsed_ms,
    }
