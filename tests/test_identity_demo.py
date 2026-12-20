"""Check the self-contained trace viewer against the bundled FASTA fixture."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from examples import offline_identity


class TraceViewerTests(unittest.TestCase):
    def test_export_preserves_record_and_step_links(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            with patch.object(offline_identity, "ROOT", root):
                asyncio.run(offline_identity.export_demo())
            page = (root / "outputs/identity/index.html").read_text(encoding="utf-8")
        payload = page.split('id="data">', 1)[1].split("</script>", 1)[0]
        first, second, blocked = json.loads(payload)["cases"]
        self.assertEqual([first["requested_record"], second["requested_record"]],
                         ["protein_a", "protein_b"])
        self.assertAlmostEqual(first["gravy"], -0.49)
        self.assertAlmostEqual(second["gravy"], -0.57)
        for case in (first, second):
            steps = case["executed_steps"]
            self.assertEqual(case["initial_plan"], ["compute_gravy"])
            self.assertEqual([step["tool_name"] for step in steps], case["repaired_plan"])
            self.assertEqual(steps[1]["output_artifact_ids"][0],
                             steps[2]["input_artifact_ids"]["amino acid sequence"])
        self.assertFalse(blocked["completed"])
        self.assertEqual(blocked["issues"], ["INVALID_SOURCE_ORDER"])
        self.assertEqual(blocked["called_tools"], [])
        self.assertNotIn("gravy", blocked)
