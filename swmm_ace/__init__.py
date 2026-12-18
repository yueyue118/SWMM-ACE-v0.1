"""SWMM-ACE v0.1 — Agent-Centric Environment for Urban Drainage Simulation & Retrofit."""

from __future__ import annotations

__version__ = "0.1"

from .ci import CIReport, GateResult, PhysicalCI, StressWorstCase
from .compiler import CompileReport, PatchCompiler
from .patches import Patch, parse_patch
from .contract import ContractVerifyResult, TaskContract
from .engine import EngineRunResult, PySWMMEngine, ReplayWindowResult, SimulationEngine
from .fuzzer import EngineFuzzReport, EngineFuzzer
from .release import PRReleaseManager, PullRequest, ReleasePackage
from .runner import EventBookmark, EventQueryResult, RunRecording, SimulationRunner
from .vcs import Branch, DiffReport, HydraulicVCS, MergeResult, Workspace, open_workspace as open

__all__ = [
    "Branch",
    "CIReport",
    "CompileReport",
    "ContractVerifyResult",
    "DiffReport",
    "EngineFuzzReport",
    "EngineFuzzer",
    "EngineRunResult",
    "EventBookmark",
    "EventQueryResult",
    "GateResult",
    "HydraulicVCS",
    "MergeResult",
    "PRReleaseManager",
    "Patch",
    "PatchCompiler",
    "PhysicalCI",
    "PullRequest",
    "PySWMMEngine",
    "ReleasePackage",
    "ReplayWindowResult",
    "RunRecording",
    "SimulationEngine",
    "SimulationRunner",
    "StressWorstCase",
    "TaskContract",
    "Workspace",
    "open",
    "parse_patch",
]
