# BioAgent: Type-Safe Execution for Protein Tool-Using Agents

**English | [简体中文](README.zh-CN.md)**

A FASTA file contains two records. The user asks for `protein_b`. How can a downstream tool tell which record supplied its input sequence?

BioAgent binds each tool input to a typed object with an identity and source. It validates the plan before execution and can insert a uniquely authorized conversion or prune a redundant invalid step. Model replanning is optional.

[Offline example](examples/offline_identity.py) · [Installation](docs/INSTALLATION.md) · [BioToolEval](docs/BENCHMARK.md) · [Reproduce results](docs/REPRODUCIBILITY.md) · [Contribute](CONTRIBUTING.md)

[![Offline checks](https://github.com/xiaoshi405/bioagent/actions/workflows/offline-checks.yml/badge.svg)](https://github.com/xiaoshi405/bioagent/actions/workflows/offline-checks.yml)

## Download and start offline

Clone this repository or extract its source ZIP, then run commands from the repository root.

```bash
git clone https://github.com/xiaoshi405/bioagent.git
cd bioagent
```

Use **Python 3.13**. Installation downloads the dependencies. The examples then run offline without API keys, model weights or background services.

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux/macOS. If PowerShell blocks activation, replace `python` below with `.venv\Scripts\python.exe`.

```bash
python -m pip install -r requirements.txt
python scripts/check_environment.py --mode core
python examples/offline_identity.py
```

The [fixture](tests/fixtures/fasta/multi_protein.fasta) contains two sequences of equal length. Look for these three cases in the output.

| Request | GRAVY | Execution |
|---|---:|---|
| `protein_a` | −0.49 | The downstream input matches the selected sequence. |
| `protein_b` | −0.57 | Switching records changes the result. |
| `protein_b` with an unknown source | — | Execution stops with an empty `called_tools` list. |

### Verify the source and reproduce the figures

These commands check the release files, exercise the local API and reconstruct results from archived records.

```bash
python scripts/verify_release_assets.py
python examples/offline_api.py
python scripts/reproduce_paper_results.py --output outputs/reproduced
```

Check `outputs/reproduced/` for `main_metrics.csv`, `verification.json` and two figures in PDF, SVG and PNG. Pass `--no-plots` for data checks alone.

## Runtime and optional agent interface

The registry contains 20 protein-analysis tools covering sequences, FASTA records/collections, PDB chains, and alignment objects. The tool API can run independently:

```bash
python -m uvicorn ToolsAgent.ToolsFuns.Biology.main:app --host 127.0.0.1 --port 8000
```

For the full agent and web interface, install the optional dependencies. A CPU-only PyTorch wheel avoids installing GPU libraries on machines that do not need them:

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-agent.txt
python scripts/init_env.py
```

The initializer copies `example.env` to `.env` on first use and preserves existing settings. Set `API_KEY`, `API_BASE` and `MODEL_NAME` for your own OpenAI-compatible provider. The backend reads these values from `.env`; the web interface does not override them.

The retrieval model is [BAAI/bge-small-zh](https://huggingface.co/BAAI/bge-small-zh), matching the archived model family. Download its complete snapshot, or point `BGE_MODEL_PATH` to an existing local copy:

```bash
hf download BAAI/bge-small-zh --local-dir bge_model
python scripts/check_environment.py --mode agent --before-index
python -m scripts.fix_my_index
python scripts/start_demo.py
```

Open **http://127.0.0.1:8501** after all three services report ready. The launcher starts the protein tool API (8000), agent backend (50005) and Streamlit interface (8501), then stops its own processes on Ctrl+C. You can also start each service in a separate terminal; see [installation](docs/INSTALLATION.md).

Binding, validation and deterministic repair are enabled in `example.env`, which also points to the bundled toxicity reference CSV. Model-backed requests send their inputs to the configured provider and may incur charges. Downloading embedding weights is a separate first-time setup step; offline examples and result reconstruction need neither these weights nor an API key.

## Benchmark and paper evidence

BioToolEval provides 150 frozen protein-analysis tasks, including 125 execution/repair tasks and 25 rejection tasks, with the input fixtures, gold contracts, source records, schemas and freeze manifests. The evaluated behaviors are explained in [benchmark documentation](docs/BENCHMARK.md).

| Study | Design | Released evidence |
|---|---|---|
| Component study | Shared initial plans; seven conditions; two models; three repeats; 6,300 runs | Archived repeat metrics and source data for the result plot |
| Framework comparison | Independent planning; five methods; two models; three repeats; 4,500 planned units | All 4,500 per-run analysis rows, recorded token counts, summary and paired-effect tables; historical missing units remain marked |
| Controlled repair | 30 cases in six registered families | Frozen suite, runner, trace schemas and offline regression tests |

Natural recovery and the controlled bridge suite are separate evidence sources. The main execution endpoints are expected-behavior outcome, execute-task completion and safe rejection. Object/output correctness and answer correctness have their own labels and coverage.

See [reproduction](docs/REPRODUCIBILITY.md) for the evidence levels, frozen code/input verification, offline table/plot reconstruction and instructions for a separately versioned new run.

The [scoring guide](docs/SCORING.md) describes the execution and correctness labels. Original frozen sources are kept in `reproduction/frozen_source.zip`.

## Main modules

```text
app/                          configuration and model/tool interfaces
ToolsAgent/ToolsFuns/Biology/  protein tool API and registry
scripts/                      artifact binding, validation, execution, recovery and evaluation
scripts/external_baselines/   framework adapters and budget/resource controls
evaluation/biotooleval/        frozen tasks, schemas, sources and fixtures
third_party/                  pinned official baseline core files and licenses
tests/                        offline runtime, tool and adapter regression tests
examples/                     runnable fixture-based examples
results/                      archived labels, metrics, figure data and environment records
```

## Source, license and citation

BioAgent derives from [SciToolAgent](https://github.com/HICAI-ZJU/SciToolAgent). The inherited retrieval/planning architecture and BioAgent runtime additions are described in [UPSTREAM.md](UPSTREAM.md). Official CodeAct, SciToolAgent and Biomni core files are pinned and verified independently; see [baseline adaptation](docs/BASELINES.md).

The root MIT license retains the original copyright. Each vendored component retains its own license, including Biomni's Apache-2.0 license. Biological source data retain their recorded database terms; see [data sources](docs/DATA_SOURCES.md).

Cite the software and upstream work using [CITATION.cff](CITATION.cff). See [release checks](docs/RELEASE.md) and [changelog](CHANGELOG.md) for the packaged version and maintenance workflow.

Software version [0.1.0](docs/RELEASE_NOTES_v0.1.0.md) · [Report an issue](https://github.com/xiaoshi405/bioagent/issues/new/choose) · [Security](SECURITY.md)
