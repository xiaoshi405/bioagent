"""Check local setup, test discovery and archived-result verification."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts import init_env
from scripts import reproduce_paper_results as reproduction
from scripts import run_release_tests as runner


class LocalSetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_init_preserves_existing_configuration(self):
        (self.root / "example.env").write_bytes(b"API_KEY=\n")
        self.assertTrue(init_env.initialize(self.root))
        env = self.root / ".env"
        self.assertEqual(env.read_bytes(), b"API_KEY=\n")
        env.write_bytes(b"local settings\n")
        self.assertFalse(init_env.initialize(self.root))
        self.assertEqual(env.read_bytes(), b"local settings\n")

    def test_new_test_must_have_a_group(self):
        (self.root / "test_extra.py").touch()
        with self.assertRaisesRegex(ValueError, "unassigned"):
            runner.check_inventory(self.root, {"core": []})

    def test_missing_and_duplicate_tests_fail(self):
        (self.root / "test_shared.py").touch()
        with self.assertRaisesRegex(ValueError, "missing.*duplicate"):
            runner.check_inventory(self.root, {"core": ["gone", "shared"], "other": ["shared"]})

    def test_empty_suite_fails(self):
        (self.root / "test_empty_release_fixture.py").touch()
        with self.assertRaisesRegex(ValueError, "No tests discovered"):
            runner.load_suite(self.root, ["empty_release_fixture"])

    def test_reproduction_cannot_write_to_archives(self):
        for name in ("results/framework", "outputs/../results", ".."):
            with self.subTest(name=name), self.assertRaises(ValueError):
                reproduction.output_directory(self.root, name)


class EvidenceTests(unittest.TestCase):
    def test_resource_ids_match_recorded_units(self):
        base = reproduction.ROOT / "results/framework"
        runs = reproduction.rows(base / "run_analysis.csv")
        resources = reproduction.rows(base / "resource_runs.csv")
        reproduction.verify_units(runs, resources)
        missing = next(row for row in runs if row["scoring_status"] != "recorded")
        resources[0]["unit_id"] = missing["unit_id"]
        with self.assertRaisesRegex(ValueError, "recorded units"):
            reproduction.verify_units(runs, resources)

    def test_optimized_python_rejects_inconsistent_summary(self):
        code = (
            "from scripts import reproduce_paper_results as r\n"
            "base = r.ROOT / 'results/framework'\n"
            "data = r.rows(base / 'main_metrics.csv')\n"
            "data[0]['planned'] = '-1'\n"
            "r.verify_summary(r.aggregate_runs(r.rows(base / 'run_analysis.csv')), data)"
        )
        result = subprocess.run([sys.executable, "-O", "-c", code], cwd=reproduction.ROOT,
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("planned mismatch", result.stderr)

    def test_incomplete_token_pair_fails(self):
        row = dict(unit_id="test", observed_input_tokens="3", observed_output_tokens="",
                   llm_responses="1")
        with self.assertRaisesRegex(ValueError, "incomplete observed token"):
            reproduction.token_count(row)


if __name__ == "__main__":
    unittest.main()
