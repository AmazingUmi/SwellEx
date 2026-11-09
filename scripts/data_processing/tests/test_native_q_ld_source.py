from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.data_processing.kraken import sha256_file
from scripts.data_processing.native_q_ld_source import CLASS_GRID, load_plan, partition_groups, verify_inputs

ROOT = Path(__file__).resolve().parents[3]
PLANS = ROOT / "scripts/remote_workflow/presets/academic_baselines/full_methods_20261109/native_q"


class NativeQLdSourceTests(unittest.TestCase):
    def test_formal_groups_preserve_53130_and_endpoints(self):
        plan = load_plan(PLANS / "ld-source-formal-data.json")
        groups = partition_groups(plan)
        self.assertEqual(len(groups["coordinate_group_ids"]), 53130)
        self.assertEqual(len(groups["train_group_ids"])*7, 47817)
        self.assertEqual(len(groups["validation_group_ids"])*7, 5313)
        self.assertIn("range-00000", groups["train_group_ids"])
        self.assertIn("range-07589", groups["train_group_ids"])
        self.assertFalse(set(groups["train_group_ids"]) & set(groups["validation_group_ids"]))
        self.assertEqual(plan["class_grid_km"], CLASS_GRID)
        self.assertEqual(plan["source"]["range_first_km"], .5)
        self.assertFalse(any("Origindata" in path for path in plan["inputs"]))
        self.assertNotIn("raw_root", plan)

    def test_reject_redefined_grid_and_recording_inputs(self):
        plan = load_plan(PLANS / "ld-source-gate-data.json")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"plan.json"
            for change in (lambda p: p.update(raw_root="/measured"), lambda p: p["source"].update(range_first_km=1.),
                           lambda p: p["class_grid_km"].update(count=164), lambda p: p["inputs"].update({"/measured.h5": "0"*64})):
                modified = deepcopy(plan); change(modified)
                path.write_text(json.dumps(modified))
                with self.assertRaises(ValueError):
                    load_plan(path)

    def test_verifier_binds_exact_five_files_and_detects_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = {}
            for name in ("case.env", "source.json", "kraken.exe", "field.exe"):
                path = root/name; path.write_text(name); items[name] = {"path": str(path), "sha256": sha256_file(path)}
            build = root/"build.json"
            build.write_text(json.dumps({"source_manifest": items["source.json"], "binaries": {"kraken": items["kraken.exe"], "field": items["field.exe"]}}))
            pinned = {row["path"]: row["sha256"] for row in items.values()}
            pinned[str(build)] = sha256_file(build)
            plan = {"input_env": str(root/"case.env"), "build_manifest": str(build), "inputs": pinned}
            verify_inputs(plan, pinned)
            with self.assertRaisesRegex(ValueError, "Outer pinned"):
                verify_inputs(plan, {})
            (root/"case.env").write_text("changed")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                verify_inputs(plan, pinned)


if __name__ == "__main__":
    unittest.main()
