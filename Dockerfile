FROM python:3.13-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 \
    MPLBACKEND=Agg PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TOXIN_PROTEIN=data/toxin_protein.csv
WORKDIR /opt/bioagent
RUN useradd --create-home --user-group --uid 10001 bioagent \
    && mkdir logs uploads outputs .cache state \
    && chown bioagent:bioagent logs uploads outputs .cache state
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt && python -m pip check

FROM base AS runtime
COPY app/ app/
COPY ToolsAgent/ ToolsAgent/
COPY scripts/ scripts/
COPY data/ data/
COPY tests/fixtures/ tests/fixtures/
COPY examples/ examples/
COPY results/ results/
COPY reproduction/plotting/ reproduction/plotting/
COPY LICENSE UPSTREAM.md ./
COPY docs/THIRD_PARTY_NOTICES.md docs/DATA_SOURCES.md docs/
USER bioagent
RUN python scripts/check_environment.py --mode core

FROM runtime AS agent
USER root
COPY requirements-agent.txt app.py web_demo.py ./
RUN python -m pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir -r requirements-agent.txt \
    && python -m pip check
ENV PERSIST_DIR=state/storage BGE_MODEL_PATH=/models/bge
USER bioagent
EXPOSE 8501
HEALTHCHECK --start-period=150s --interval=20s --timeout=5s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3)"]
CMD ["python", "scripts/start_demo.py", "--web-host", "0.0.0.0"]

FROM runtime AS offline
CMD ["python", "examples/offline_identity.py"]
