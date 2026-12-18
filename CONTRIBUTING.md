# Contributing to BioAgent

Questions and bug reports are welcome in English or Chinese. Use the [issue tracker](https://github.com/xiaoshi405/bioagent/issues/new/choose) for reproducible problems and proposals. For sensitive issues, follow [SECURITY.md](SECURITY.md). Please read the [community guidelines](CODE_OF_CONDUCT.md).

## First change

1. Fork the repository and create a branch from `main`. Follow the [Python 3.13 setup](docs/INSTALLATION.md).
2. Reproduce the issue with a bundled fixture where possible. Add a test for the behavior you change. Register new `tests/test_*.py` modules in one group in [the test runner](scripts/run_release_tests.py).
3. Run the relevant checks from the repository root. Core tests use `requirements.txt` and need no API key.

```bash
python scripts/run_release_tests.py --group core
```

For agent or adapter changes, install `requirements-tests.txt` in a fresh Python 3.13 environment and run `python scripts/run_release_tests.py --group all`. Keep model-backed dependencies in a separate environment.

## Before opening a pull request

Stage the intended files. The manifest covers every tracked path, so documentation and test changes also need updated checksums. Avoid unrelated edits in the working tree.

```bash
python scripts/update_release_manifest.py
python scripts/update_release_manifest.py --write
git add RELEASE_MANIFEST.json
python scripts/verify_release_assets.py
git diff --cached --stat
```

Describe the behavior change, checks run and any new dependencies. Keep keys, uploads, logs, indexes and model weights out of commits. Retain upstream licenses and attribution.

## Research artifacts

Preserve tool names, input types, identity and provenance contracts. A failed tool result must never become a usable downstream artifact. Keep natural recovery and controlled repair evidence separate.

The [release checks](docs/RELEASE.md) protect the archived inputs, source snapshot, results and official baseline files. Discuss a separately versioned configuration before changing a frozen method, prompt, budget or scoring rule.
