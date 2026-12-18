# SWMM-ACE v0.1 中文使用说明

[English](README.md)

SWMM-ACE 为排水管网模拟与改造提供智能体交互环境。用户通过 YAML 契约指定基础管网、允许修改的对象、单价和核验条件。智能体提交工程动作，系统将其编译为 SWMM 模型，记录每次修改，并对提交版本重新验收。

本仓库提供方法实现、全新构造的小型管网和软件测试。论文所用管网、观测、题面、对话、仿真输出、统计结果及图件均未收录。合成示例仅用于验证软件行为。

## 从合成示例开始

建议在新的 Python 3.12 虚拟环境中运行。以下命令从仓库根目录执行。

```powershell
python -m pip install -e ".[dev]"
python -m examples.demo
python -m pytest -q
```

[示例程序](examples/demo.py) 先检查一次禁止的缩径，再新建分支修改管道，运行 PySWMM，回放流量峰值前后各 30 秒的过程，最后按示例预算验收。运行产物位于临时目录。安装完依赖后，示例可离线运行，无需大模型账户或单独的 SWMM 命令行程序。

## 调用智能体工具

```python
from tempfile import TemporaryDirectory
from swmm_ace.agent import NativeToolAdapter

with TemporaryDirectory() as work:
    agent = NativeToolAdapter("examples/toy.yaml", work, budget_cny=20_000)
    print(agent.available_tools())
    edit = agent.execute_tool("patch", {
        "patches": ["upgrade_conduit('P1', to='DN450', align='invert')"]
    })
    if edit["passed"]:
        print(agent.execute_tool("events", {"type": "peak_flow", "link": "P1"}))
        print(agent.execute_tool("submit", {})["status"])
```

| 操作 | 用途 |
| --- | --- |
| `inspect`、`patch` | 查看资产，编译工程动作并反馈约束和成本 |
| `run`、`events`、`sql`、`replay` | 仿真、按事件定位、查询录像和按时间窗重放 |
| `branch`、`diff`、`merge` | 比较独立方案，按共同祖先合并修改 |
| `ci`、`submit` | 检查当前版本，提交时重新验收并冻结通过的会话 |

适配器中的 `patch` 使用相对母版的累计目标，重复修改同一字段时以后一次为准。直接调用核心包的 `Branch.apply` 时，新增库容按当前版本继续累加。两种接口的区别会影响工程量和核价。

`submit` 返回的 `released` 只表示本地会话通过检查。该动作不会向网络发送任何内容，工程审批需单独完成。适配器没有进程隔离、鉴权或资源配额。接入外部调用方前，请限制可用工具、审查操作，并仅使用可信的输入、求解器与 SQL 查询。

## 替换为自己的工程

1. 从[示例契约](examples/toy.yaml)和[示例管网](examples/toy.inp)开始，使用自包含的国际单位制模型。`model.base_inp` 相对 YAML 文件解析。每个会话使用新的工作目录，建议放在仓库外。
2. 本地改造接口需要正预算，默认不运行基准专用压力情景。直接使用 `workspace.ci` 时，请在未适配情景前传入 `run_stress=False`。本地验收仅覆盖已配置的检查。
3. 如需改造寻优，在用户自己的契约中配置 `model.official_swmm_cli`，按需指定 `focus_nodes`。检查搜索器内预设的管径与库容集合是否适用于项目。
4. 完整任务模式用 `NativeToolAdapter(task, work, root=inputs)`，独立终审用 `judge_submission(task, candidate, root=inputs)`。任务字典须符合 [rules.py](swmm_ace/rules.py) 中的规则，包括母版锁定指纹、验收目标和外部求解器。该模式按 Windows 命令行程序及同目录的 `swmm5.dll` 校验。请自行准备合法取得的组件。
5. 率定任务还需要自备监测断面、时间轴与观测序列。评分函数假设初始流量为零，报告和模拟同时开始。需要留出观测的任务应将其内容与智能体隔离。

内置的部分节点分组、降雨时刻、排口与孔口编号针对特定网络。换网前请核对 [ci.py](swmm_ace/ci.py)、[scenarios.py](swmm_ace/scenarios.py) 和 [rules.py](swmm_ace/rules.py)。工程单价和阈值也应按实际项目复核。软件仅供研究，工程应用前需由专业人员审查。

[工程交付代码](swmm_ace/release.py) 会在本地写出管网、验收记录和证据文件。对自己的交付包，可执行 `python verify.py <evidence.json路径> <runswmm.exe路径>` 复核。保管好这些运行文件，避免提交到源码仓库。
