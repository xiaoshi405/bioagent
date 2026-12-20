"""Run the existing fixture-based scientific-object identity demonstration."""
from pathlib import Path
import argparse
import asyncio
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.paper_identity_probe import FIXTURE, ROOT, main, run_case


async def export_demo():
    cases = [await run_case(record, trace=True) for record in ("protein_a", "protein_b")]
    cases.append(await run_case("protein_b", corrupt_source=True, trace=True))
    for case in cases[:2]:
        if not all(case[field] for field in ("completed", "gravy_matches_gold",
                                              "selected_record_matches_gold",
                                              "downstream_artifact_matches_selector_output")):
            raise RuntimeError("Record verification failed")
    if cases[2]["called_tools"] or cases[2]["issues"] != ["INVALID_SOURCE_ORDER"]:
        raise RuntimeError("Unexpected behavior for an invalid source")
    payload = json.dumps({"file": FIXTURE.name, "cases": cases}).replace("<", r"\u003c")
    template = Path(__file__).with_name("identity.html").read_text(encoding="utf-8")
    page = (ROOT / "outputs" / "identity" / "index.html").resolve()
    page.relative_to(ROOT / "outputs")
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(template.replace("__TRACE_DATA__", payload), encoding="utf-8")
    print(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", action="store_true", help="Export the three local traces as a web page")
    args = parser.parse_args()
    asyncio.run(export_demo() if args.html else main())
