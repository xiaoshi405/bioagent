# BioAgent：蛋白质工具智能体的类型安全执行

**[English](README.md) | 简体中文**

BioAgent 为蛋白质分析智能体提供工具执行层。模型提出计划，运行时检查每一步使用的对象、身份和来源，再调用注册工具。项目包含 **20 个工具**、**150 道 BioToolEval 任务**和可离线复现的论文结果。

[快速上手](#下载并运行离线示例) · [Docker](docs/DOCKER.md) · [完整安装](docs/INSTALLATION.md) · [BioToolEval](docs/BENCHMARK.md) · [结果复现](docs/REPRODUCIBILITY.md) · [参与贡献](#contributing)

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)](docs/INSTALLATION.md)
[![Latest release](https://img.shields.io/github/v/release/xiaoshi405/bioagent)](https://github.com/xiaoshi405/bioagent/releases/latest)
[![MIT license](https://img.shields.io/badge/License-MIT-2E805E)](LICENSE)
[![Docker supported](https://img.shields.io/badge/Docker-supported-2476C5)](docs/DOCKER.md)
[![Offline checks](https://github.com/xiaoshi405/bioagent/actions/workflows/offline-checks.yml/badge.svg)](https://github.com/xiaoshi405/bioagent/actions/workflows/offline-checks.yml)
[![Container checks](https://github.com/xiaoshi405/bioagent/actions/workflows/containers.yml/badge.svg)](https://github.com/xiaoshi405/bioagent/actions/workflows/containers.yml)

![BioAgent 架构图，展示对象绑定、执行前验证、确定性修复以及执行结果回写](docs/assets/architecture.svg)

当计划缺少必要步骤时，运行时可以插入唯一获准的转换，或剪除冗余的无效步骤。修复后重新验证，未通过的计划不会执行。模型重规划可按需启用。

<a name="下载并运行离线示例"></a>

## 🚀 快速开始

克隆仓库或解压源码 ZIP，进入仓库根目录后执行命令。

```bash
git clone https://github.com/xiaoshi405/bioagent.git
cd bioagent
```

使用 **Python 3.13**。首次安装需要下载依赖。以下示例可以离线运行，无需密钥、模型权重或后台服务。

```bash
python -m venv .venv
```

在 Windows PowerShell 中执行 `.venv\Scripts\Activate.ps1`，在 Linux/macOS 中执行 `source .venv/bin/activate`。如果 PowerShell 限制激活脚本，后续命令可用 `.venv\Scripts\python.exe` 替代 `python`。

```bash
python -m pip install -r requirements.txt
python scripts/check_environment.py --mode core
python examples/offline_identity.py --html
```

打开 `outputs/identity/index.html`，切换查看三次本地运行的真实轨迹。[示例 FASTA](tests/fixtures/fasta/multi_protein.fasta) 中的两条序列长度相同。选择 `protein_a` 时 GRAVY 为 −0.49，选择 `protein_b` 时为 −0.57。切换到 **Invalid source** 可查看来源无效时的执行前拦截，工具调用数为零。

![离线运行截图，选择器输出的 artifact_0004 进入 compute_gravy](docs/assets/identity.png)

图中初始计划只包含 `compute_gravy`。运行时补入解析与选择步骤，随后把选中序列的 `artifact_0004` 交给下游。省略 `--html` 可在终端查看 JSON。

## ⚙️ 运行时与智能体界面

注册表包含 20 个蛋白质分析工具，覆盖序列、FASTA 记录及集合、PDB 链和比对对象。工具 API 可独立启动：

```bash
python -m uvicorn ToolsAgent.ToolsFuns.Biology.main:app --host 127.0.0.1 --port 8000
```

完整 Agent 和网页界面需要额外依赖。没有 GPU 需求时，可先安装 CPU 版 PyTorch，避免安装 GPU 库：

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-agent.txt
python scripts/init_env.py
```

初始化命令从 `example.env` 创建 `.env`，保留已有配置。填写自己的 OpenAI 兼容服务 `API_KEY`、`API_BASE` 和 `MODEL_NAME`。后端统一从 `.env` 读取，网页不覆盖这些设置。

检索使用 [BAAI/bge-small-zh](https://huggingface.co/BAAI/bge-small-zh)，与归档模型系列一致。下载完整模型快照，或将 `BGE_MODEL_PATH` 指向已有本地模型：

```bash
hf download BAAI/bge-small-zh --local-dir bge_model
python scripts/check_environment.py --mode agent --before-index
python -m scripts.fix_my_index
python scripts/start_demo.py
```

三个服务全部就绪后，打开 **http://127.0.0.1:8501**。统一启动器管理蛋白质工具 API（8000）、Agent 后端（50005）和 Streamlit 界面（8501），按 Ctrl+C 会停止由它启动的进程。也可以在三个终端中分别启动，见[安装指南](docs/INSTALLATION.md)。

`example.env` 默认开启 artifact binding、validation 和 deterministic repair，并设置随仓库提供的毒性参考 CSV 路径。模型请求会将输入发送到配置的服务商，可能产生 API 费用。嵌入权重下载属于首次配置步骤；离线示例和结果复现均不需要这些权重或密钥。

## 📊 BioToolEval 基准测试

BioToolEval 包含 150 道冻结的蛋白质分析题，其中 125 道执行或修复题、25 道拒绝题，附输入文件、gold contract、来源记录、schema 和冻结清单。评价行为见[基准说明](docs/BENCHMARK.md)。

| 研究 | 设计 | 仓库提供的证据 |
|---|---|---|
| 组件消融 | 共享初始计划；7 个条件；2 个模型；3 次重复；6,300 runs | 归档的重复级指标与结果图源数据 |
| 框架比较 | 独立规划；5 种方法；2 个模型；3 次重复；4,500 个计划单元 | 全部 4,500 行逐次分析记录、已记录 token、汇总和配对效应表；历史缺失单元仍明确标记 |
| 受控修复 | 6 个注册修复家族，共 30 个案例 | 冻结套件、运行器、trace schema 和离线回归测试 |

自然恢复与受控桥接套件是两个独立证据来源。主要执行指标为 expected-behavior outcome、execute-task completion 和 safe rejection；对象及输出正确性、回答正确性各有自己的标签和覆盖率。

## 🧪 实验复现

使用[快速开始](#下载并运行离线示例)中配置的环境即可校验发布文件、测试本地 API 并离线复现图表。

```bash
python scripts/verify_release_assets.py
python examples/offline_api.py
python scripts/reproduce_paper_results.py --output outputs/reproduced
```

`outputs/reproduced/` 中会生成 `main_metrics.csv`、`verification.json` 和两张结果图（PDF、SVG、PNG）。仅核对数据时可加 `--no-plots`。

[复现指南](docs/REPRODUCIBILITY.md)说明证据层级、冻结代码和输入校验、离线表图重建，以及另行版本化的新实验流程。

[评分说明](docs/SCORING.md)介绍执行与正确性标签。原始冻结源码保存在 `reproduction/frozen_source.zip`。

## 📂 项目结构

```text
app/                          配置、模型与工具接口
ToolsAgent/ToolsFuns/Biology/  蛋白质工具 API 和注册表
scripts/                      artifact 绑定、验证、执行、恢复与评测
scripts/external_baselines/   框架适配器和预算、资源控制
evaluation/biotooleval/        冻结题目、schema、来源记录和输入文件
third_party/                  固定版本的官方 baseline 核心代码与许可证
tests/                        运行时、工具与适配器离线回归测试
examples/                     使用已有测试输入的可运行示例
results/                      归档标签、指标、配图数据与环境记录
```

<a name="contributing"></a>

## 🤝 参与贡献

欢迎从以下小任务入手。

- 🔧 **工具** — 接入一个蛋白质分析工具，附上示例输入和测试。
- 🧬 **工作流** — 用一个简短示例展示如何在工具之间传递选中的记录。
- 📊 **基准测试** — 提出一个新案例，说明输入来源和预期结果。
- 🛡️ **运行时** — 测试验证器如何处理记录歧义或输入缺失。
- 🐛 **问题反馈** — 提供最小复现示例，说明预期行为。
- 📚 **文档** — 改进中文或英文安装指南和使用示例。

可以用中文或英文[提交问题或建议](https://github.com/xiaoshi405/bioagent/issues/new/choose)，也可以按照[贡献指南](CONTRIBUTING.md)提交 Pull Request。

## 📖 引用

引用 BioAgent 及上游项目 SciToolAgent 时，请参阅 [CITATION.cff](CITATION.cff)。

## 📄 许可证与项目来源

BioAgent 基于 [SciToolAgent](https://github.com/HICAI-ZJU/SciToolAgent) 开发。继承的检索和规划架构，以及新增运行时机制，见 [UPSTREAM.md](UPSTREAM.md)。CodeAct、SciToolAgent 和 Biomni 的官方核心文件固定版本并独立校验，见[适配说明](docs/BASELINES.md)。

项目的 [MIT 许可证](LICENSE)保留原始版权声明。第三方组件保留各自的许可证，包括 Biomni 的 Apache-2.0。生物数据沿用记录的数据库使用条款，见[数据来源](docs/DATA_SOURCES.md)。

打包版本与维护流程见[发布说明](docs/RELEASE.md)和[更新记录](CHANGELOG.md)。

软件版本 [0.1.0](docs/RELEASE_NOTES_v0.1.0.md) · [问题反馈](https://github.com/xiaoshi405/bioagent/issues/new/choose) · [安全说明](SECURITY.md)
