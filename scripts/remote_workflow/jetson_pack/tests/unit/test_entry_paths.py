"""Check the CLI boundaries without connecting to a device or starting a collector."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts.remote_workflow.jetson_pack.benchmark import runner
from scripts.remote_workflow.jetson_pack.measurement import telemetry_collector as tc


class EntryPaths(unittest.TestCase):
    def test_historical_writers_have_no_cli(self):
        for name in ("analysis.summary", "analysis.plots"):
            cmd = [sys.executable, "-B", "-m", "scripts.remote_workflow.jetson_pack." + name]
            proc = subprocess.run(cmd, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[5])
            self.assertNotEqual(proc.returncode, 0, name)
            self.assertIn("E_ARCHIVE_ONLY", proc.stderr)

    def test_runner_does_not_need_the_analysis_package(self):
        # Read the sources too, since a lazy import would only fail once V4 runs on the board.
        code = ("import sys\nfrom pathlib import Path\n"
                "from scripts.remote_workflow.jetson_pack.benchmark import runner\n"
                "mods = {n: m for n, m in sys.modules.items() if '.jetson_pack.' in n}\n"
                "assert 'scripts.remote_workflow.jetson_pack.verification.precision_audit' in mods\n"
                "bad = [n for n, m in mods.items() if '.analysis' in n\n"
                "       or 'jetson_pack.analysis' in Path(m.__file__).read_text(encoding='utf-8')]\n"
                "assert not bad, bad\n")
        proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[5])
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_board_collector_checks_parent_and_child_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            project = root / "project"
            src = project / "scripts/remote_workflow/jetson_pack/measurement/telemetry_collector.py"
            folder = root / "results/runs/demo/telemetry"
            folder.mkdir(parents=True)
            config = folder / "collector_spec.json"
            spec = tc.SamplerSpec("run", "batch", "plan", .1, .5,
                                  *(str(folder / n) for n in ("samples.csv", "ready", "stop", "done")),
                                  parent_pid=os.getpid())
            with patch.object(tc.ep, "JETSON_ROOT", root), patch.object(tc, "__file__", str(src)), \
                    patch.object(Path, "cwd", return_value=project), patch.object(subprocess, "Popen") as spawn:
                tc._check_paths(spec, config, cwd=project)
                for key in ("output_csv", "ready_path", "stop_path", "done_path"):
                    bad = replace(spec, **{key: str(root / key)})
                    with self.assertRaisesRegex(tc.CollectorStartError, "E_DEPLOYMENT"):
                        tc.TelemetryCollectorHandle(bad).start()
                    self.assertFalse(config.exists())
                    config.write_text(bad.to_json())
                    with patch.object(sys, "stderr"):
                        self.assertEqual(tc.main(["--spec", str(config)]), tc.RC_BAD_SPEC)
                    config.unlink()
                for kw in (dict(cwd=root), dict(spec_path=root / "old.json"), dict(command=["old"])):
                    with self.assertRaisesRegex(tc.CollectorStartError, "E_DEPLOYMENT"):
                        tc.TelemetryCollectorHandle(spec, **kw).start()
                with patch.object(Path, "cwd", return_value=root), self.assertRaises(tc.CollectorStartError):
                    tc._check_paths(spec, config, cwd=project)
                (folder / "done").symlink_to(root / "outside")
                with self.assertRaisesRegex(tc.CollectorStartError, "E_DEPLOYMENT"):
                    tc.TelemetryCollectorHandle(spec).start()
                spawn.assert_not_called()
                self.assertFalse(config.exists())
                self.assertFalse((root / "outside").exists())

    def test_offline_exception_requires_temporary_mock_sysfs_and_non_board(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            spec = tc.SamplerSpec("pilot", "test", "plan", .1, .5,
                                  *(str(folder / n) for n in ("samples.csv", "ready", "stop", "done")),
                                  parent_pid=os.getpid(), sysfs_root=str(folder / "sys"))
            config = folder / "collector_spec.json"
            with patch.object(runner, "_on_jetson", return_value=False):
                tc._check_paths(spec, config, cwd=Path.cwd())
                with self.assertRaises(tc.CollectorStartError):
                    tc._check_paths(replace(spec, sysfs_root="/sys"), config, cwd=Path.cwd())
            with patch.object(runner, "_on_jetson", return_value=True), self.assertRaises(tc.CollectorStartError):
                tc._check_paths(spec, config, cwd=Path.cwd())
