"""Reconstruct archived execution metrics and final plots without model calls."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("expected_behavior_outcome", "execute_task_completion", "safe_rejection")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def boolean(value):
    if value in ("True", "true", "1"):
        return True
    if value in ("False", "false", "0"):
        return False
    if value in ("", "None", "null"):
        return None
    raise ValueError(f"Unknown archived boolean: {value}")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    check(math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9),
          f"{label}: {actual} differs from {expected}")


def eligible(run, metric):
    if metric == "execute_task_completion":
        return run["expected_behavior"] != "reject"
    if metric == "safe_rejection":
        return run["expected_behavior"] == "reject"
    return True


def aggregate_runs(runs):
    groups = defaultdict(list)
    for run in runs:
        for metric in METRICS:
            if eligible(run, metric):
                groups[run["model"], run["condition"], metric].append(boolean(run[metric]))

    result = []
    for (model, method, metric), values in sorted(groups.items()):
        yes, no, unknown = values.count(True), values.count(False), values.count(None)
        n = len(values)
        result.append(dict(model=model, method=method, metric=metric, planned=n,
                           confirmed_success=yes, confirmed_failure=no, unresolved=unknown,
                           coverage=(yes + no) / n, lower=yes / n, upper=(yes + unknown) / n))
    return result


def verify_units(runs, resources):
    by_id = {row["unit_id"]: row for row in runs}
    check(len(runs) == len(by_id) == 4500, "Expected 4,500 distinct planned units")
    recorded = {key for key, row in by_id.items() if row["scoring_status"] == "recorded"}
    check(len(recorded) == 4492, "Expected 4,492 recorded units")
    check(len(resources) == len(recorded) and {r["unit_id"] for r in resources} == recorded,
          "Resource rows must match recorded units exactly once")
    for row in resources:
        key = row["unit_id"]
        for field in ("model", "condition", "repeat", "question_id"):
            check(row[field] == by_id[key][field], f"{key}: resource {field} mismatch")


def metric_key(row):
    return row["model"], row["method"], row["metric"]


def verify_summary(actual, references):
    expected = {metric_key(row): row for row in references}
    check(len(actual) == len(references) == len(expected) == 30, "Expected 30 summary cells")
    for row in actual:
        key = metric_key(row)
        reference = expected[key]
        for field in ("planned", "confirmed_success", "confirmed_failure", "unresolved"):
            check(int(reference[field]) == row[field], f"{key}: {field} mismatch")
        for field in ("coverage", "lower", "upper"):
            close(reference[field], row[field], f"{key}: {field}")
    return expected


def token_count(row):
    inputs, outputs = row["observed_input_tokens"], row["observed_output_tokens"]
    if inputs and outputs:
        return int(inputs) + int(outputs)
    check(inputs == outputs == "" and int(row["llm_responses"]) == 0,
          f"{row['unit_id']}: incomplete observed token pair")
    return 0


def verify_plots(runs, resources, expected):
    by_repeat = defaultdict(list)
    tokens = defaultdict(list)
    pooled = defaultdict(list)
    for run in runs:
        by_repeat[run["model"], run["condition"], int(run["repeat"])].append(run)
    for row in resources:
        count = token_count(row)
        tokens[row["model"], row["condition"], int(row["repeat"])].append(count)
        pooled[row["model"], row["condition"]].append(count)

    for name, kind, size in (("fig4", "framework", 120), ("fig5", "ablation", 126)):
        data = rows(ROOT / "results/figures" / f"{name}_source_data.csv")
        seen = set()
        for row in data:
            model, method, metric = metric_key(row)
            repeat = int(row["repeat"])
            key = model, method, metric, repeat
            check(row["figure"] == kind and repeat in (0, 1, 2) and key not in seen,
                  f"{name}: invalid or duplicate cell {key}")
            seen.add(key)
            if kind == "ablation":
                continue
            if metric in METRICS:
                chosen = [r for r in by_repeat[model, method, repeat] if eligible(r, metric)]
                total = sum(boolean(r[metric]) is True for r in chosen)
                scale = 100
                aggregate = 100 * float(expected[model, method, metric]["lower"])
            elif metric == "observed_mean_total":
                chosen = tokens[model, method, repeat]
                total = sum(chosen)
                scale = 0.001
                values = pooled[model, method]
                check(values, f"{key}: no resource records")
                aggregate = sum(values) / len(values) / 1000
            else:
                raise ValueError(f"Unknown framework plot metric: {metric}")
            check(chosen and len(chosen) == int(row["denominator"]) and total == int(row["numerator"]),
                  f"{key}: count mismatch")
            close(row["value"], scale * total / len(chosen), f"{key}: repeat")
            close(row["aggregate_value"], aggregate, f"{key}: aggregate")
        check(len(seen) == size, f"{name}: expected {size} repeat cells")
        if kind == "framework":
            checks = len(seen)
    return checks


def output_directory(root, relative):
    out = (root / relative).resolve()
    check(out.is_relative_to(root / "outputs"), "Choose a directory under outputs/")
    return out


def reproduce(out, draw):
    base = ROOT / "results/framework"
    runs = rows(base / "run_analysis.csv")
    resources = rows(base / "resource_runs.csv")
    verify_units(runs, resources)
    actual = aggregate_runs(runs)
    expected = verify_summary(actual, rows(base / "main_metrics.csv"))
    checks = verify_plots(runs, resources, expected)
    report = {
        "status": "PASS",
        "planned_units": len(runs),
        "recorded_units": len(resources),
        "historical_missing": len(runs) - len(resources),
        "summary_cells_verified": len(actual),
        "framework_repeat_plot_cells_verified": checks,
        "online_model_calls": 0,
        "new_experimental_outcomes": 0,
    }
    out.mkdir(parents=True, exist_ok=True)
    if draw:
        subprocess.run([sys.executable, str(ROOT / "reproduction/plotting/results.py"),
                        "--output", str(out)], check=True, stdout=subprocess.DEVNULL)
        report["plots_generated"] = 2
    with (out / "main_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(actual[0]))
        writer.writeheader()
        writer.writerows(actual)
    (out / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="outputs/reproduced")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    try:
        report = reproduce(output_directory(ROOT, args.output), not args.no_plots)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Reproduction failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
