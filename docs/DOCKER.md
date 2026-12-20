# Docker

Use Docker with Linux containers and the Compose v2 plugin (2.24 or newer). Run commands in the repository root. The two targets share Python 3.13 and the core tools.

## Offline examples

The build downloads packages. The offline container runs with networking disabled. It has no provider configuration, model weights or exposed ports.

On Linux, set the container user to the owner of the output directory before running Compose. Windows and macOS Docker Desktop users can normally use the default.

```bash
mkdir -p outputs
export BIOAGENT_UID=$(id -u)
```

On Windows PowerShell, create the output directory with `New-Item -ItemType Directory -Force outputs`. Then run the same commands on all platforms.

```bash
docker compose build offline
docker compose run --rm offline python examples/offline_identity.py --html
docker compose run --rm offline python examples/offline_api.py
docker compose run --rm offline python scripts/reproduce_paper_results.py
```

Open `outputs/identity/index.html` in a browser. The page lets you inspect the three recorded local runs. Tables and plots are written to `outputs/reproduced/`. To see the original JSON example, run `docker compose run --rm offline`.

## Local web agent

This optional CPU image installs PyTorch and the agent dependencies. Allow additional build time and disk space.

1. Copy `example.env` to `.env` if needed. Set `API_KEY`, `API_BASE` and `MODEL_NAME`. With Python installed, `python scripts/init_env.py` preserves an existing file.
2. Place a complete [BAAI/bge-small-zh](https://huggingface.co/BAAI/bge-small-zh) snapshot in `./bge_model`. For example, run `hf download BAAI/bge-small-zh --local-dir bge_model` with the Hugging Face CLI. The model directory is mounted read-only.
3. Build the image, check the configuration, build the local index and start the agent.

```bash
docker compose build agent
docker compose run --rm agent python scripts/check_environment.py --mode agent --before-index
docker compose run --rm agent python -m scripts.fix_my_index
docker compose up agent
```

Open [the interface](http://127.0.0.1:8501) when all services are ready. Stop with Ctrl+C and run `docker compose --profile agent down` to remove containers. The named volume retains the index. Rebuild the index when the embedding snapshot or tool registry changes. Container-local uploads and logs are discarded when the agent container is removed.

The tool and agent APIs stay on container loopback. Only the web UI is published to host loopback. Keep this demo on a trusted local machine. The agent sends submitted requests, inputs and tool returns to your configured provider and can incur charges. Keep secrets in the runtime environment and outside the build context.

## Troubleshooting

- If output creation fails on Linux, check that `outputs/` belongs to your user and that `BIOAGENT_UID` matches `id -u`.
- If the agent cannot start, confirm the model directory exists and run the configuration check above. Use `docker compose run --rm agent python scripts/check_environment.py --mode agent` to inspect the index.
- Run the full release verifier and test suite from a [source checkout](INSTALLATION.md). Runtime images contain the files needed for the examples and agent.
