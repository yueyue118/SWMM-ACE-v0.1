# SWMM-ACE v0.1

SWMM-ACE lets an agent propose drainage network changes, run SWMM and check the exact model it intends to submit. A YAML contract defines the baseline model, permitted edits, protected fields, cost schedule and numerical tolerances. Each successful change creates a version that can be compared, replayed or merged.

[中文说明](README.zh-CN.md) · [Synthetic network](examples/toy.inp) · [Example contract](examples/toy.yaml) · [Agent interface](swmm_ace/agent/adapter.py)

## Try the synthetic example

Use Python 3.12 in a fresh virtual environment. Run these commands at the repository root.

```sh
python -m pip install -e ".[dev]"
python -m examples.demo
python -m pytest -q
```

The [demo](examples/demo.py) checks a forbidden pipe reduction, creates a branch for a wider pipe, runs PySWMM and replays a minute around the peak flow. It checks the candidate against an illustrative budget. A temporary directory holds every generated file. After installation the demo works offline without an inference service or separate SWMM executable.

## Drive the environment with structured actions

The following session runs on the same small network. The caller supplies a tool name and a dictionary of arguments. A model client can use this interface without receiving file system access or credentials.

```python
from tempfile import TemporaryDirectory
from swmm_ace.agent import NativeToolAdapter

with TemporaryDirectory() as work:
    agent = NativeToolAdapter("examples/toy.yaml", work, budget_cny=20_000)
    print(agent.available_tools())
    action = {"patches": ["upgrade_conduit('P1', to='DN450', align='invert')"]}
    edit = agent.execute_tool("patch", action)
    if edit["passed"]:
        print(agent.execute_tool("events", {"type": "peak_flow", "link": "P1"}))
        review = agent.execute_tool("submit", {})
        print(review["status"], review["version_id"])
```

- Use `inspect` to see assets, `branch` to try alternatives, and `diff` or `merge` to compare them. `run`, `sql`, `events` and `replay` inspect simulations.
- In the adapter, editing the same asset field replaces its prior target relative to the baseline. In the lower-level [workspace API](swmm_ace/vcs.py), a second `Branch.apply` can add more storage to the current state.
- `ci` evaluates the current version. `submit` checks it again and freezes a successful session. Engineering approval is separate. The `released` flag is local to the session and sends nothing over the network.
- Treat the adapter as a local API. It has no process isolation, resource limits or authentication. Use trusted models, contracts, executables and SQL queries. Review agent actions and restrict available tools before exposing them to an external caller.

## Method and scope

| Stage | Implementation |
| --- | --- |
| Validate and compile actions | [Contract](swmm_ace/contract.py), [patch language](swmm_ace/patches.py), [intent handling](swmm_ace/intents.py), [compiler](swmm_ace/compiler.py) |
| Simulate and inspect | [Engine](swmm_ace/engine.py), [recordings and replay](swmm_ace/runner.py) |
| Compare and combine designs | [HydraulicVCS](swmm_ace/vcs.py), [differences](swmm_ace/branch_diff.py), [costing](swmm_ace/costing.py) |
| Search under constraints | [Design search](swmm_ace/agent/design_search.py), [hydrologic calibration](swmm_ace/agent/hydro_search.py) |
| Review a candidate | [Physical checks](swmm_ace/ci.py), [scenario transforms](swmm_ace/scenarios.py), [independent assessment](swmm_ace/agent/cold_judge.py) |
| Verify a local engineering handoff | [Packaging](swmm_ace/release.py), [verification script](verify.py) |

The repository contains the method, synthetic teaching inputs and software tests. Research networks, observation series, task instances, provider settings, transcripts, simulation outputs, statistics and manuscript files are excluded. The example is solely for exercising the implementation.

## Using your own inputs

Start with a self-contained SI network and the structure of the example YAML. Resolve `model.base_inp` relative to that YAML. Set a new workspace for each session. Keep workspaces, reports, backups and local evidence bundles outside the checkout.

- **Local retrofit.** Use a contract path with a positive budget. The adapter applies the local engineering checks without benchmark stress scenarios. When using the workspace API on other networks, set `run_stress=False` until the scenario transformations have been adapted and checked.
- **Benchmark interface.** A dictionary passed to `NativeToolAdapter(task, work, root=inputs)` or `judge_submission(task, candidate, root=inputs)` must meet the schema in [rules.py](swmm_ace/rules.py). The latter performs a fresh check of a submitted file. The schema expects a locked baseline, task-specific acceptance criteria, a Windows SWMM command-line executable in `model.official_swmm_cli` and its adjacent `swmm5.dll`. The executables are supplied separately by the user.
- **Calibration.** Supply your own monitoring data, time grid and link identifiers. The scorer assumes zero initial flow and synchronized report and simulation starts. Some task profiles require separate held-out observations. Keep their contents outside agent prompts.
- **Network-specific rules.** The built-in benchmark uses named monitoring nodes, rainfall patterns, assets and a fixed set of design choices. Inspect [rules.py](swmm_ace/rules.py), [ci.py](swmm_ace/ci.py) and [scenarios.py](swmm_ace/scenarios.py) before applying those checks elsewhere. For local design search, configure the CLI and supply appropriate `focus_nodes` if a local flooding penalty is desired.

Numerical tolerances, construction costs and rules need project-specific review. The implementation is a research tool. Have a qualified engineer review any design before deployment.
