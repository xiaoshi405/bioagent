"""Run offline regression tests by dependency group."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GROUPS = {
    "core": (
        "artifact_pool type_checker structured_plan initial_artifacts typed_executor "
        "fasta_analysis tool_parameters topology_v2_tools tool_request_guard "
        "release_maintenance source_provenance release_checks identity_demo"
    ).split(),
    "runtime": (
        "typed_planning_runtime hierarchical_recovery controlled_repair controlled_repair_v2 "
        "plan_sampling evaluation_metrics evaluation_scoring evaluation_trace llm_client "
        "embedding_runtime release_entrypoints"
    ).split(),
    "baselines": (
        "external_baselines external_experiment external_scoring external_resources "
        "external_operational_analysis codeact_adapter biomni_adapter scitoolagent_adapter f1_audit"
    ).split(),
}


def check_inventory(directory, groups):
    files = {path.relative_to(directory).as_posix() for path in directory.rglob("test_*.py")}
    counts = Counter(f"test_{name}.py" for names in groups.values() for name in names)
    problems = {
        "unassigned": files - counts.keys(),
        "missing": counts.keys() - files,
        "duplicate": {name for name, count in counts.items() if count > 1},
    }
    errors = [f"{kind}: {', '.join(sorted(paths))}" for kind, paths in problems.items() if paths]
    if errors:
        raise ValueError("Check GROUPS in scripts/run_release_tests.py. " + ". ".join(errors))


def load_suite(directory, names):
    suite = unittest.TestSuite()
    for name in names:
        filename = f"test_{name}.py"
        tests = unittest.defaultTestLoader.discover(
            str(directory), pattern=filename, top_level_dir=str(directory)
        )
        if not tests.countTestCases():
            raise ValueError(f"No tests discovered in {filename}")
        suite.addTests(tests)
    return suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=[*GROUPS, "all"], default="core")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        path = (ROOT / args.report).resolve()
        if not path.is_relative_to(ROOT / "outputs") or path.suffix.lower() != ".json":
            parser.error("Choose a JSON report under outputs/.")
    directory = ROOT / "tests"
    names = sum(GROUPS.values(), []) if args.group == "all" else GROUPS[args.group]
    try:
        check_inventory(directory, GROUPS)
        suite = load_suite(directory, names)
    except ValueError as exc:
        parser.error(str(exc))

    result = unittest.TextTestRunner().run(suite)
    summary = {
        "group": args.group,
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "success": result.wasSuccessful(),
    }
    print(json.dumps(summary))
    if args.report:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
