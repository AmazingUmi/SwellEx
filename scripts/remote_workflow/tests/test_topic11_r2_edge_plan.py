"""Topic 11 R2 edge_plan contracts: frozen plan, layered digests, credential, lock, resume.

Pure standard library; no Jetson, GPU or numpy.  Every negative case asserts the specific error code.
"""
from __future__ import annotations

import ast
import copy
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import timedelta

PROJECT = Path(__file__).resolve().parents[3]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.remote_workflow import edge_plan as ep

ASSET_CSV = PROJECT / "doc" / "topic11-asset-plan.csv"
R2_ID = "20261215T074500Z-topic11-r2"
SHA = "a" * 64


def synthetic_rows():
    def row(cid, method, lat, pow_, trt, static):
        return {"config_id": cid, "method": method, "latency": lat, "power": pow_, "trt": trt,
                "static_gpu": static, "discrete": False}
    return [row("cpk_full", "CPK-Net", True, True, True, True), row("ld_full", "LD", True, True, True, False),
            row("aca_sparse", "ACA", True, False, False, False), row("bartlett", "Bartlett", True, True, False, False)]


def make_plan(*, kind="formal", deps=None, modes=("15W", "10W"), rows=None, **overrides):
    body = ep.r1_default_plan_body(rows or synthetic_rows(), r2_id=R2_ID, kind=kind, modes=modes)
    body["dependencies"] = deps if deps is not None else []
    body.update(overrides)
    return ep.finalize_plan(body)


DEPS = [{"dep_id": "dep-frontend", "description": "frontend", "required": True,
         "allowed_methods": ["recheck_r1", "execute_r2"]},
        {"dep_id": "dep-extra", "description": "optional extra", "required": False,
         "allowed_methods": ["recheck_r1", "not_applicable"]}]


def write(path: Path, text: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def make_project(root: Path) -> Path:
    write(root / "scripts/__init__.py")
    write(root / "scripts/remote_workflow/__init__.py")
    edge = "scripts/remote_workflow/edge_benchmark"
    write(root / f"{edge}/__init__.py", "THRESH = 1\n")
    write(root / f"{edge}/export_wrappers.py", "from scripts.network_training.neural.model import REG\n")
    write(root / f"{edge}/streaming_frontends.py", "X = 1\n")
    write(root / f"{edge}/jetson_runner.py",
          "from . import timing_core\n\ndef run():\n    from scripts.network_training.neural.helpers import H\n"
          "    import importlib\n    return importlib.import_module('scripts.remote_workflow.edge_benchmark.deploy_loader')\n")
    write(root / f"{edge}/timing_core.py", "T = 1\n")
    write(root / f"{edge}/deploy_loader.py", "D = 1\n")
    write(root / "scripts/network_training/__init__.py")
    write(root / "scripts/network_training/neural/__init__.py")
    write(root / "scripts/network_training/neural/model.py", "REG = {}\n")
    write(root / "scripts/network_training/neural/helpers.py", "H = 1\n")
    write(root / "scripts/remote_workflow/topic11_jetson_edge_summary.py", "S = 1\n")
    write(root / "scripts/remote_workflow/topic11_jetson_edge_plots.py", "P = 1\n")
    write(root / "scripts/remote_workflow/edge_plan.py", "E = 1\n")
    write(root / "scripts/remote_workflow/tests/test_x.py", "T = 1\n")
    write(root / "uv.lock", "lock\n")
    write(root / "pyproject.toml", "[project]\n")
    write(root / "doc/readme.md", "doc\n")
    return root


def prep_validations(code_sha=SHA, source_sha="b" * 64):
    return [{"suite": s, "validation_id": f"{s}-run-1", "status": "PASS", "source_sha256": source_sha,
             "code_sha256": code_sha} for s in ("quick", "smoke")]


class TempCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(os.path.realpath(self._tmp.name))


# ---------------------------------------------------------------------------
class PlanSchemaTests(unittest.TestCase):
    def test_valid_plan_round_trip_and_id(self):
        plan = make_plan(deps=DEPS)
        self.assertEqual(plan["plan_id"], ep.compute_plan_id(plan))
        self.assertEqual(ep.validate_plan(json.loads(json.dumps(plan)))["plan_id"], plan["plan_id"])

    def _expect(self, code, mutate):
        plan = copy.deepcopy(make_plan(deps=DEPS))
        mutate(plan)
        plan["plan_id"] = ep.compute_plan_id(plan)
        with self.assertRaises(ep.PlanError) as ctx:
            ep.validate_plan(plan)
        self.assertEqual(ctx.exception.code, code, ctx.exception.message)

    def test_unknown_fields_rejected_at_every_level(self):
        self._expect("E_PLAN_UNKNOWN_FIELD", lambda p: p.update(surprise=1))
        self._expect("E_PLAN_UNKNOWN_FIELD", lambda p: p["warmup"].update(surprise=1))
        self._expect("E_PLAN_UNKNOWN_FIELD", lambda p: p["assets"][0].update(surprise=1))
        self._expect("E_PLAN_UNKNOWN_FIELD", lambda p: p["budget"].update(surprise=1))

    def test_missing_and_invalid_values(self):
        self._expect("E_PLAN_MISSING_FIELD", lambda p: p.pop("budget"))
        self._expect("E_PLAN_SCHEMA", lambda p: p.update(kind="trial"))
        self._expect("E_PLAN_SCHEMA", lambda p: p.update(modes=["20W"]))
        self._expect("E_PLAN_SCHEMA", lambda p: p["measurement"].update(windows=0))
        self._expect("E_PLAN_SCHEMA", lambda p: p["warmup"].update(windows=True))
        self._expect("E_PLAN_SCHEMA", lambda p: p["assets"].append(dict(p["assets"][0])))
        self._expect("E_PLAN_SCHEMA", lambda p: p["threads"].pop("cpu4"))
        self._expect("E_PLAN_SCHEMA", lambda p: p["budget"].update(total_max_s=1.0, per_item_max_s=2.0))
        self._expect("E_PLAN_SCHEMA", lambda p: p["dependencies"][0].update(allowed_methods=["not_applicable"]))

    def test_plan_id_must_match_content(self):
        plan = make_plan()
        plan["version"] = "tampered"
        with self.assertRaises(ep.PlanError) as ctx:
            ep.validate_plan(plan)
        self.assertEqual(ctx.exception.code, "E_PLAN_ID")

    def test_formal_requires_decided_parameters_and_no_pilot_section(self):
        self._expect("E_PLAN_PARAMETER_UNDECIDED", lambda p: p["sampling"]["power_interval_ms"].update(selected=None))
        self._expect("E_PLAN_PARAMETER_UNDECIDED", lambda p: p["sampling"]["power_interval_ms"].update(selected=123.0))
        self._expect("E_PLAN_SCHEMA", lambda p: p.update(pilot={"max_rounds": 2, "confirmation_rounds": 1}))
        pilot = make_plan(kind="pilot")  # pilot may leave sampling undecided
        self.assertEqual(pilot["kind"], "pilot")

    def test_duplicate_json_key_rejected_on_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text('{"schema": "x", "schema": "y"}', encoding="utf-8")
            with self.assertRaises(ep.PlanError) as ctx:
                ep.load_plan(path)
            self.assertEqual(ctx.exception.code, "E_PLAN_JSON")


class KeyExpansionTests(unittest.TestCase):
    def test_synthetic_rules(self):
        plan = make_plan()
        keys = ep.expand_keys(plan, "15W")
        names = {(k[2], k[3], k[4]) for k in keys if k[1] == 1}
        self.assertIn(("latency", "gpu_static", "cpk_full"), names)
        self.assertIn(("power", "cpu1", "cpk_full"), names)            # CPK-Net extra
        self.assertNotIn(("power", "cpu1", "ld_full"), names)
        self.assertIn(("power", "gpu_native", "ld_full"), names)        # not static -> gpu_native
        self.assertNotIn(("power", "trt_accel", "bartlett"), names)
        self.assertEqual(len(keys), len(set(keys)))

    def test_selection_filter_and_units(self):
        plan = make_plan(selection={"config_ids": ["cpk_full"], "kinds": ["latency"], "rounds": [1]})
        keys = ep.expand_keys(plan, "15W")
        self.assertTrue(all(k[4] == "cpk_full" and k[2] == "latency" and k[1] == 1 for k in keys))
        plan = make_plan(variants=["default", "observer-off"], selection={"config_ids": ["cpk_full"], "rounds": [1]})
        self.assertEqual(len(ep.expand_units(plan, "15W")), 2 * len(ep.expand_keys(plan, "15W")))

    def test_unknown_mode_and_empty_selection(self):
        plan = make_plan(modes=("15W",))
        with self.assertRaises(ep.PlanError) as ctx:
            ep.expand_keys(plan, "10W")
        self.assertEqual(ctx.exception.code, "E_PLAN_MODE")
        empty = make_plan(selection={"config_ids": ["nope"]})
        with self.assertRaises(ep.PlanError) as ctx:
            ep.expand_keys(empty, "15W")
        self.assertEqual(ctx.exception.code, "E_PLAN_EMPTY")

    @unittest.skipUnless(ASSET_CSV.is_file(), "asset plan CSV not present")
    def test_r1_default_matrix_471_and_942_keys(self):
        rows = ep.load_asset_rows(ASSET_CSV)
        plan = make_plan(rows=rows)
        single, dual = ep.expand_keys(plan, "15W"), ep.expand_keys(plan, "15W") + ep.expand_keys(plan, "10W")
        self.assertEqual(len(single), 471)
        self.assertEqual(len(dual), 942)
        for rnd in ep.R1_ROUNDS:
            self.assertEqual(sum(1 for k in single if k[1] == rnd and k[2] == "latency"), 111)
            self.assertEqual(sum(1 for k in single if k[1] == rnd and k[2] == "power"), 46)

    @unittest.skipUnless(ASSET_CSV.is_file(), "asset plan CSV not present")
    def test_regression_against_r1_build_expected_keys_and_block_order(self):
        # Reconciliation only: the edge_plan module itself never imports the edge_benchmark package.
        from scripts.remote_workflow.edge_benchmark import (
            BLOCK_SEED_BASE, POWER_MODE_CONTRACTS, PROTECTED_OUTPUT_DIRS, ROUNDS, build_expected_keys, load_asset_plan)
        from scripts.remote_workflow.edge_benchmark.jetson_runner import build_mode_plan
        r1_rows = load_asset_plan(ASSET_CSV)
        plan = make_plan(rows=ep.load_asset_rows(ASSET_CSV))
        for mode in ("15W", "10W"):
            self.assertEqual(ep.expand_keys(plan, mode), build_expected_keys(r1_rows, modes=(mode,)))
        r1_order = [(t["power_mode"], t["round"], t["kind"], t["backend"], t["config_id"])
                    for t in build_mode_plan(r1_rows, "15W")["tasks"]]
        self.assertEqual(ep.order_keys(plan, "15W"), r1_order)
        self.assertEqual(ep.R1_BLOCK_SEED_BASE, BLOCK_SEED_BASE)
        self.assertEqual(ep.R1_ROUNDS, ROUNDS)
        self.assertEqual(ep.PROTECTED_OUTPUT_DIRS, PROTECTED_OUTPUT_DIRS)
        self.assertEqual(ep.POWER_MODE_CONTRACTS, POWER_MODE_CONTRACTS)

    def test_fixed_order_keeps_expansion_order(self):
        plan = make_plan()
        body = {k: v for k, v in plan.items() if k not in ("plan_id", "schema")}
        body["order"] = {**body["order"], "policy": "fixed"}
        fixed = ep.finalize_plan(body)
        self.assertEqual(ep.order_keys(fixed, "15W"), ep.expand_keys(fixed, "15W"))
        self.assertNotEqual(ep.order_keys(plan, "15W"), ep.expand_keys(plan, "15W"))


# ---------------------------------------------------------------------------
class PathGuardTests(TempCase):
    def setUp(self):
        super().setUp()
        self.project = self.tmp / "proj"
        (self.project / "output/data").mkdir(parents=True)
        self.guard = ep.PathGuard(self.project)

    def test_allowed_and_layout(self):
        layout = ep.OutputLayout(self.project, R2_ID)
        for path in (layout.pilot_dir("pilot-0001"), layout.frozen_dir(SHA), layout.verification_dir("verify-0001"),
                     layout.run_dir("run-0001", "15W")):
            self.assertTrue(str(path).startswith(str(self.project / "output/data/topic11-jetson-supplement-r2" / R2_ID)))

    def test_protected_directories_refused(self):
        data = self.project / "output/data"
        for name in ("topic11-jetson-edge-summary", "topic11-acceptance-20261215T024812Z",
                     "topic11-remediation-review-20261215T050724Z", "topic10-complete-sparse-summary",
                     "topic11-jetson-edge-summary-r2"):
            with self.assertRaises(ep.PathGuardError) as ctx:
                self.guard.check(data / name / "x.json")
            self.assertEqual(ctx.exception.code, "E_PROTECTED", name)

    def test_outside_root_and_bad_ids(self):
        with self.assertRaises(ep.PathGuardError) as ctx:
            self.guard.check(self.project / "output/data/other/x.json")
        self.assertEqual(ctx.exception.code, "E_OUTSIDE_ROOT")
        layout = ep.OutputLayout(self.project, R2_ID)
        for bad in ("../escape", "a/b", "", "x"):
            with self.assertRaises(ep.PathGuardError) as ctx:
                layout.verification_dir(bad)
            self.assertEqual(ctx.exception.code, "E_BAD_ID")
        with self.assertRaises(ep.PathGuardError):
            layout.run_dir("run-0001", "20W")

    def test_symlink_components_refused(self):
        base = self.project / "output/data/topic11-jetson-supplement-r2" / R2_ID
        base.mkdir(parents=True)
        protected = self.project / "output/data/topic11-jetson-edge-summary"
        protected.mkdir()
        (base / "run").symlink_to(protected)
        with self.assertRaises(ep.PathGuardError) as ctx:
            self.guard.check(base / "run" / "run-0001" / "15W" / "f.json")
        self.assertIn(ctx.exception.code, ("E_SYMLINK", "E_PROTECTED"))
        # a symlink that stays inside the tree is still refused
        elsewhere = self.project / "output/data/topic11-jetson-supplement-r2" / "real"
        elsewhere.mkdir()
        (base / "link").symlink_to(elsewhere)
        with self.assertRaises(ep.PathGuardError) as ctx:
            self.guard.check(base / "link" / "f.json")
        self.assertEqual(ctx.exception.code, "E_SYMLINK")

    def test_symlinked_root_refused(self):
        real = self.tmp / "real_root"
        real.mkdir()
        link = self.tmp / "link_root"
        link.symlink_to(real)
        with self.assertRaises(ep.PathGuardError) as ctx:
            ep.PathGuard(self.project, [link]).check(link / "x")
        self.assertEqual(ctx.exception.code, "E_SYMLINK")

    def test_atomic_write_uses_guard(self):
        with self.assertRaises(ep.PathGuardError):
            ep.atomic_write_json(self.project / "output/data/topic11-jetson-edge-summary/x.json", {}, guard=self.guard)
        self.assertFalse((self.project / "output/data/topic11-jetson-edge-summary").exists())


class AtomicPublishTests(TempCase):
    def test_publish_marker_has_digests_without_self_digest(self):
        record = ep.atomic_publish(self.tmp / "out", {"a.json": {"x": 1}, "b.txt": "hello"}, marker="unit")
        self.assertEqual(set(record["files"]), {"a.json", "b.txt"})
        self.assertNotIn("sha256", {k for k in record if k != "files"})
        self.assertEqual(ep.verify_published(self.tmp / "out", "unit"), [])
        self.assertEqual(sorted(p.name for p in (self.tmp / "out").iterdir() if p.name.endswith(".tmp")), [])

    def test_no_overwrite_and_tamper_detection(self):
        ep.atomic_publish(self.tmp / "out", {"a.txt": "1"}, marker="unit")
        with self.assertRaises(ep.PublishError) as ctx:
            ep.atomic_publish(self.tmp / "out", {"a.txt": "2"}, marker="unit")
        self.assertEqual(ctx.exception.code, "E_EXISTS")
        (self.tmp / "out/a.txt").write_text("tampered", encoding="utf-8")
        self.assertEqual(ep.verify_published(self.tmp / "out", "unit"), ["digest_mismatch:a.txt"])
        (self.tmp / "out/a.txt").unlink()
        self.assertEqual(ep.verify_published(self.tmp / "out", "unit"), ["missing:a.txt"])
        self.assertEqual(ep.verify_published(self.tmp / "nope", "unit"), ["marker_missing"])

    def test_unsafe_member_names(self):
        for name in ("../x", "/abs", "a//b", "a/../b", ""):
            with self.assertRaises(ep.PublishError) as ctx:
                ep.atomic_publish(self.tmp / "out", {name: "x"})
            self.assertEqual(ctx.exception.code, "E_BAD_NAME", name)

    def test_failed_replace_leaves_no_partial_file_or_temp(self):
        from unittest import mock
        target = self.tmp / "out" / "x.json"
        with mock.patch("os.replace", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                ep.atomic_write_json(target, {"x": 1})
        self.assertFalse(target.exists())
        self.assertEqual(list((self.tmp / "out").iterdir()), [])

    def test_write_once_never_rewrites_history(self):
        path = self.tmp / "first_check.json"
        ep.write_once_json(path, {"v": 1})
        before = path.read_bytes()
        ep.write_once_json(path, {"v": 1})                     # identical: no-op
        with self.assertRaises(ep.PublishError) as ctx:
            ep.write_once_json(path, {"v": 2})
        self.assertEqual(ctx.exception.code, "E_RECORD_EXISTS")
        self.assertEqual(path.read_bytes(), before)


# ---------------------------------------------------------------------------
class CodeDigestTests(TempCase):
    def setUp(self):
        super().setUp()
        self.root = make_project(self.tmp / "p")
        self.base = ep.code_digest_layers(self.root)

    def files(self, layer):
        return set(self.base["layers"][layer]["files"])

    def modify(self, rel, text="changed\n"):
        write(self.root / rel, text)
        return ep.classify_change(self.base, ep.code_digest_layers(self.root))

    def test_layers_use_ast_closure_including_lazy_relative_and_import_module(self):
        edge = "scripts/remote_workflow/edge_benchmark"
        measurement = self.files("measurement")
        self.assertIn(f"{edge}/timing_core.py", measurement)                 # relative import
        self.assertIn("scripts/network_training/neural/helpers.py", measurement)   # function-body import
        self.assertIn(f"{edge}/deploy_loader.py", measurement)               # import_module literal
        self.assertIn("scripts/network_training/neural/model.py", self.files("numeric"))
        self.assertIn("uv.lock", self.files("numeric") & self.files("measurement"))
        self.assertIn("scripts/remote_workflow/topic11_jetson_edge_summary.py", self.files("analysis"))
        self.assertNotIn("scripts/remote_workflow/topic11_jetson_edge_summary.py", self.files("numeric"))
        for layer in ep.CODE_LAYERS:
            self.assertRegex(self.base["layers"][layer]["digest"], r"^[0-9a-f]{64}$")
        self.assertEqual(self.base["unclassified"], {})
        self.assertEqual(self.base["snapshot"]["file_count"], len(self.base["snapshot"]["files"]))

    def test_shared_file_counts_in_every_reaching_layer(self):
        edge = "scripts/remote_workflow/edge_benchmark"
        self.assertEqual(set(self.base["membership"][f"{edge}/__init__.py"]), {"numeric", "measurement", "analysis"} & set(
            self.base["membership"][f"{edge}/__init__.py"]))
        self.assertIn("numeric", self.base["membership"][f"{edge}/__init__.py"])
        self.assertIn("measurement", self.base["membership"][f"{edge}/__init__.py"])

    def test_numeric_change_requires_everything_and_revokes_credentials(self):
        result = self.modify("scripts/network_training/neural/model.py")
        self.assertIn("numeric", result["changed_layers"])
        self.assertEqual(result["redo"], list(ep.VERIFICATION_STEPS))
        self.assertFalse(result["credentials_valid"])
        self.assertIn("refreeze", result["actions"])

    def test_measurement_only_change_redoes_v5_to_v7_not_frontend_or_fidelity(self):
        result = self.modify("scripts/remote_workflow/edge_benchmark/timing_core.py")
        self.assertEqual(set(result["changed_layers"]), {"measurement"})
        self.assertEqual(result["redo"], ["V1", "V5", "V6", "V7"])
        self.assertNotIn("V3", result["redo"])
        self.assertNotIn("V4", result["redo"])
        self.assertFalse(result["credentials_valid"])

    def test_dependency_lock_change_hits_numeric_and_measurement(self):
        result = self.modify("uv.lock")
        self.assertEqual(set(result["changed_layers"]), {"numeric", "measurement"})

    def test_plot_only_change_keeps_credentials_summary_change_readjudicates(self):
        plots = self.modify("scripts/remote_workflow/topic11_jetson_edge_plots.py")
        self.assertEqual(set(plots["changed_layers"]), {"analysis"})
        self.assertEqual(plots["redo"], [])
        self.assertTrue(plots["credentials_valid"])
        summary = self.modify("scripts/remote_workflow/topic11_jetson_edge_summary.py")
        self.assertEqual(summary["redo"], ["V7"])
        self.assertFalse(summary["credentials_valid"])

    def test_unclassified_change_blocks_by_default(self):
        write(self.root / "scripts/remote_workflow/mystery.py", "x = 1\n")
        new = ep.code_digest_layers(self.root)
        self.assertIn("scripts/remote_workflow/mystery.py", new["unclassified"])
        result = ep.classify_change(self.base, new)
        self.assertTrue(result["blocking"])
        self.assertEqual(result["unclassified"], ["scripts/remote_workflow/mystery.py"])
        self.assertIn("block_unclassified_change", result["actions"])
        self.assertFalse(result["credentials_valid"])

    def test_deleted_unclassified_file_also_blocks(self):
        write(self.root / "scripts/remote_workflow/mystery.py", "x = 1\n")
        with_file = ep.code_digest_layers(self.root)
        (self.root / "scripts/remote_workflow/mystery.py").unlink()
        self.assertTrue(ep.classify_change(with_file, ep.code_digest_layers(self.root))["blocking"])

    def test_exempt_changes_do_not_block(self):
        write(self.root / "doc/readme.md", "new doc\n")
        write(self.root / "scripts/remote_workflow/tests/test_x.py", "changed\n")
        result = ep.classify_change(self.base, ep.code_digest_layers(self.root))
        self.assertFalse(result["blocking"])
        self.assertTrue(result["credentials_valid"])
        self.assertEqual(result["redo"], [])
        self.assertEqual(len(result["exempt_changed"]), 2)

    def test_unchanged_snapshot_has_no_changes_and_digests_are_stable(self):
        again = ep.code_digest_layers(self.root)
        self.assertEqual(ep.layer_digests(again), ep.layer_digests(self.base))
        self.assertEqual(ep.classify_change(self.base, again)["changed"], [])

    def test_pycache_and_mac_litter_are_ignored(self):
        write(self.root / "scripts/remote_workflow/__pycache__/x.pyc", "x")
        write(self.root / "scripts/remote_workflow/._junk.py", "x")
        self.assertEqual(ep.layer_digests(ep.code_digest_layers(self.root)), ep.layer_digests(self.base))

    def test_symlink_in_snapshot_rejected(self):
        (self.root / "scripts/link.py").symlink_to(self.root / "uv.lock")
        with self.assertRaises(ep.FreezeError) as ctx:
            ep.code_digest_layers(self.root)
        self.assertEqual(ctx.exception.code, "E_SNAPSHOT_SYMLINK")

    def test_real_repository_digest_places_this_module_in_measurement(self):
        digests = ep.code_digest_layers(PROJECT)
        measurement = digests["layers"]["measurement"]["files"]
        for rel in ("scripts/remote_workflow/edge_plan.py", "scripts/remote_workflow/edge_dispatch.py",
                    "scripts/remote_workflow/edge_benchmark/jetson_runner.py"):
            self.assertIn(rel, measurement)
        self.assertIn("uv.lock", digests["layers"]["numeric"]["files"])
        self.assertIn("scripts/remote_workflow/topic11_jetson_edge_summary.py", digests["layers"]["analysis"]["files"])
        edge_unclassified = [r for r in digests["unclassified"] if "/edge_benchmark/" in r]
        self.assertEqual(edge_unclassified, [], "new edge_benchmark modules must be added to DEFAULT_LAYER_SPECS")


class FreezeTests(TempCase):
    def setUp(self):
        super().setUp()
        self.root = make_project(self.tmp / "p")
        self.plan = make_plan(deps=DEPS)
        self.plan_path = write(self.tmp / "plan.json", json.dumps(self.plan))
        self.params = write(self.tmp / "params.json", "{}")
        self.kwargs = dict(project_root=self.root, plan=self.plan, plan_files={"plan": self.plan_path},
                           parameter_files={"params": self.params}, input_signatures={"axes": "sig"},
                           weights={"w": SHA}, references={"r": SHA}, engines={"e": SHA},
                           environment={"device": {"mode": "15W"}, "runtime": {"torch": "2.5"}},
                           preparation_validations=prep_validations())

    def test_manifest_has_hashes_layers_and_no_self_digest(self):
        manifest = ep.build_freeze_manifest(**self.kwargs)
        self.assertNotIn("manifest_sha256", manifest)
        self.assertEqual(manifest["plan_files"]["plan"]["sha256"], ep.sha256_file(self.plan_path))
        self.assertEqual(set(manifest["digests"]["code"]), {"numeric", "measurement", "analysis", "snapshot"})
        self.assertEqual(manifest["expected_keys"]["15W"]["count"], len(ep.expand_keys(self.plan, "15W")))

    def test_freeze_writes_once(self):
        out = self.tmp / "frozen"
        path, manifest, digest = ep.freeze(out_dir=out, **self.kwargs)
        self.assertEqual(ep.sha256_file(path), digest)
        loaded, loaded_sha = ep.load_freeze_manifest(path)
        self.assertEqual((loaded, loaded_sha), (json.loads(json.dumps(manifest)), digest))
        ep.freeze(out_dir=out, **self.kwargs)                    # identical content -> fine
        self.kwargs["weights"] = {"w": "c" * 64}
        with self.assertRaises(ep.PublishError) as ctx:
            ep.freeze(out_dir=out, **self.kwargs)
        self.assertEqual(ctx.exception.code, "E_RECORD_EXISTS")

    def test_preparation_and_environment_defects(self):
        cases = {
            "one": (prep_validations()[:1], "E_FREEZE_PREPARATION"),
            "same-id": ([{**p, "validation_id": "dup"} for p in prep_validations()], "E_FREEZE_PREPARATION"),
            "code-differs": ([prep_validations()[0], {**prep_validations()[1], "code_sha256": "c" * 64}], "E_FREEZE_PREPARATION"),
            "not-pass": ([{**prep_validations()[0], "status": "FAIL"}, prep_validations()[1]], "E_FREEZE_PREPARATION"),
        }
        for name, (prep, code) in cases.items():
            with self.subTest(name):
                with self.assertRaises(ep.FreezeError) as ctx:
                    ep.build_freeze_manifest(**{**self.kwargs, "preparation_validations": prep})
                self.assertEqual(ctx.exception.code, code)
        with self.assertRaises(ep.FreezeError) as ctx:
            ep.build_freeze_manifest(**{**self.kwargs, "environment": {"device": {}, "runtime": {"a": 1}}})
        self.assertEqual(ctx.exception.code, "E_FREEZE_ENVIRONMENT")
        with self.assertRaises(ep.FreezeError) as ctx:
            ep.build_freeze_manifest(**{**self.kwargs, "plan_files": {"plan": self.tmp / "missing.json"}})
        self.assertEqual(ctx.exception.code, "E_FREEZE_MISSING_FILE")

    def test_load_rejects_self_digest(self):
        path = write(self.tmp / "m.json", json.dumps({"schema": ep.FREEZE_SCHEMA, "manifest_sha256": SHA}))
        with self.assertRaises(ep.FreezeError) as ctx:
            ep.load_freeze_manifest(path)
        self.assertEqual(ctx.exception.code, "E_FREEZE_SELF_DIGEST")


# ---------------------------------------------------------------------------
class CredentialTests(TempCase):
    def setUp(self):
        super().setUp()
        self.root = make_project(self.tmp / "p")
        self.plan = make_plan(deps=DEPS)
        self.plan_path = write(self.tmp / "plan.json", json.dumps(self.plan))
        self.freeze, self.freeze_sha = (lambda m: (m, ep.sha256_bytes(ep._pretty_bytes(m))))(ep.build_freeze_manifest(
            project_root=self.root, plan=self.plan, plan_files={"plan": self.plan_path},
            parameter_files={}, input_signatures={"a": 1}, weights={"w": SHA}, references={"r": SHA},
            engines={"e": SHA}, environment={"device": {"d": 1}, "runtime": {"r": 1}},
            preparation_validations=prep_validations()))
        self.vdir = self.tmp / "verification"
        evidence = []
        evidence_refs = []
        for step in ep.VERIFICATION_STEPS:
            path = write(self.vdir / "steps" / f"{step}.json", json.dumps({"step": step, "detail": {"checked": True}}))
            evidence.append({"path": f"steps/{step}.json", "sha256": ep.sha256_file(path)})
            raw_path = write(
                self.vdir / "raw" / f"{step}_raw.json",
                json.dumps({"step": step, "host": "jetson-orin", "measured": {"ok": True, "samples": 700}}),
            )
            evidence_refs.append({
                "relpath": f"raw/{step}_raw.json",
                "size_bytes": raw_path.stat().st_size,
                "sha256": ep.sha256_file(raw_path),
                "step": step,
                "raw_artifact": True,
            })
        self.evidence = evidence
        self.evidence_refs = evidence_refs
        self.state_file = write(self.tmp / "device_state.txt", "NV Power Mode: 15W\n2\n")
        self.state_sha = ep.sha256_file(self.state_file)
        self.now = ep.utc_now()

    def credential(self, **overrides):
        checks = {s: {"status": "PASS", "evidence": [self.evidence[i]]} for i, s in enumerate(ep.VERIFICATION_STEPS)}
        deps = [{"dep_id": "dep-frontend", "method": "recheck_r1", "status": "PASS", "evidence": [self.evidence[2]]},
                {"dep_id": "dep-extra", "method": "not_applicable", "status": "PASS", "evidence": [self.evidence[2]]}]
        kwargs = dict(profile="full", plan=self.plan, mode="15W", verification_id="verify-0001",
                      freeze_manifest=self.freeze, freeze_manifest_sha256=self.freeze_sha,
                      digests=self.freeze["digests"], dependencies=deps, checks=checks, scope_status="PASS",
                      evidence_refs=self.evidence_refs, now=self.now)
        kwargs.update(overrides)
        return ep.build_credential(**kwargs)

    def verify(self, cred, **kw):
        kwargs = dict(plan=self.plan, mode="15W", freeze_manifest=self.freeze, freeze_manifest_sha256=self.freeze_sha,
                      now=self.now + timedelta(seconds=10), evidence_root=self.vdir)
        kwargs.update(kw)
        return ep.verify_credential(cred, **kwargs)

    def code_of(self, cred, **kw):
        with self.assertRaises(ep.CredentialError) as ctx:
            self.verify(cred, **kw)
        return ctx.exception.code

    def retag(self, cred, **changes):
        cred = {**copy.deepcopy(cred), **changes}
        cred["credential_sha256"] = ep.credential_digest(cred)
        return cred

    def test_valid_credential_accepted_and_written_atomically(self):
        cred = self.credential()
        self.assertEqual(cred["status"], "PASS")
        self.assertEqual(self.verify(cred)["verification_id"], "verify-0001")
        path = ep.write_credential(self.vdir, cred)
        self.assertEqual(self.verify(path)["credential_sha256"], cred["credential_sha256"])
        with self.assertRaises(ep.PublishError):
            ep.write_credential(self.vdir, self.retag(cred, verification_id="verify-0002"))

    def test_pilot_credentials_are_never_accepted(self):
        pilot_cred = self.credential(profile="pilot")
        self.assertEqual(pilot_cred["status"], "PILOT")
        self.assertEqual(self.code_of(pilot_cred), "E_PILOT_REJECTED")
        pilot_plan = make_plan(kind="pilot")
        self.assertEqual(self.code_of(self.credential(), plan=pilot_plan), "E_PILOT_REJECTED")
        relabelled = self.retag(self.credential(profile="pilot"), status="PASS")   # forged: PASS with profile pilot
        self.assertEqual(self.code_of(relabelled), "E_PILOT_REJECTED")

    def test_tampering_detected_even_if_unrelated_field_changes(self):
        cred = self.credential()
        cred["host"] = "forged"
        self.assertEqual(self.code_of(cred), "E_CRED_TAMPERED")
        cred = self.credential()
        cred["status"] = "FAIL"
        self.assertEqual(self.code_of(cred), "E_CRED_TAMPERED")

    def test_recomputed_digest_does_not_hide_wrong_scope(self):
        cred = self.credential()
        shortened = self.retag(cred, allowed_keys=cred["allowed_keys"][:-1])
        self.assertEqual(self.code_of(shortened), "E_KEYSET_MISMATCH")
        shortened = self.retag(cred, allowed_keys=cred["allowed_keys"] + [cred["allowed_keys"][0]])
        self.assertEqual(self.code_of(shortened), "E_KEYSET_MISMATCH")
        self.assertEqual(self.code_of(self.retag(cred, allowed_keys_sha256=SHA)), "E_KEYSET_MISMATCH")

    def test_wrong_plan_mode_and_other_mode_credential(self):
        cred = self.credential()
        other_plan = make_plan(deps=DEPS, version="other")
        self.assertEqual(self.code_of(cred, plan=other_plan), "E_PLAN_MISMATCH")
        self.assertEqual(self.code_of(cred, mode="10W"), "E_MODE_MISMATCH")
        ten = self.credential(mode="10W")
        self.assertEqual(self.code_of(ten, mode="15W"), "E_MODE_MISMATCH")
        self.assertEqual(self.verify(ten, mode="10W")["mode"], "10W")

    def test_expiry_and_future_dating(self):
        cred = self.credential(ttl_s=60)
        self.assertEqual(self.code_of(cred, now=self.now + timedelta(seconds=61)), "E_CRED_EXPIRED")
        self.assertEqual(self.code_of(cred, now=self.now - timedelta(hours=1)), "E_CRED_FUTURE")

    def test_failed_checks_scope_and_errors_block(self):
        fail_checks = {s: {"status": "PASS", "evidence": [self.evidence[0]]} for s in ep.VERIFICATION_STEPS}
        fail_checks["V4"]["status"] = "FAIL"
        failed = self.credential(checks=fail_checks)
        self.assertEqual(failed["status"], "FAIL")
        self.assertFalse(failed["authorizes_real_device"])
        self.assertEqual(self.code_of(failed), "E_CRED_STATUS")
        # Forging status=PASS alone still fails authorizes_real_device check
        forged_no_auth = self.retag(failed, status="PASS")
        self.assertEqual(self.code_of(forged_no_auth), "E_SIMULATED_CREDENTIAL_REJECTED")
        # Forging both status=PASS and authorizes_real_device=True is still caught by the step check
        forged = self.retag(failed, status="PASS", authorizes_real_device=True)
        self.assertEqual(self.code_of(forged), "E_CHECK_FAILED")
        self.assertEqual(self.credential(scope_status="PARTIAL")["status"], "FAIL")
        scope = self.retag(self.credential(), scope_status="FAIL")
        self.assertEqual(self.code_of(scope), "E_SCOPE_NOT_PASS")
        self.assertEqual(self.credential(errors=["boom"])["status"], "FAIL")

    def test_dependency_rules(self):
        cred = self.credential()
        deps = copy.deepcopy(cred["dependencies"])
        cases = {
            "E_DEP_MISSING": [deps[1]],
            "E_DEP_NA_REQUIRED": [{**deps[0], "method": "not_applicable"}, deps[1]],
            "E_DEP_METHOD": [deps[0], {**deps[1], "method": "execute_r2"}],
            "E_DEP_FAILED": [{**deps[0], "status": "FAIL"}, deps[1]],
            "E_DEP_UNKNOWN": [*deps, {**deps[0], "dep_id": "dep-ghost"}],
        }
        for code, replacement in cases.items():
            with self.subTest(code):
                self.assertEqual(self.code_of(self.retag(cred, dependencies=replacement)), code)
        # build_credential itself refuses to call a failed or N/A-required dependency a PASS
        self.assertEqual(self.credential(dependencies=[{**deps[0], "method": "not_applicable"}, deps[1]])["status"], "FAIL")

    def test_digest_binding_to_freeze_and_current_state(self):
        cred = self.credential()
        for section in ("plan", "params", "assets", "weights", "references", "device", "runtime", "engine"):
            digests = {**cred["digests"], section: "9" * 64}
            if section == "engine":
                digests["engines"] = "9" * 64
            self.assertEqual(self.code_of(self.retag(cred, digests=digests)), "E_DIGEST_MISMATCH", section)
        code = {**cred["digests"]["code"], "measurement": "9" * 64}
        self.assertEqual(self.code_of(self.retag(cred, digests={**cred["digests"], "code": code})), "E_DIGEST_MISMATCH")
        self.assertEqual(self.code_of(cred, current_digests={"code": {"numeric": "9" * 64}}), "E_DIGEST_MISMATCH")
        self.assertEqual(self.code_of(cred, current_digests={"runtime": "9" * 64}), "E_DIGEST_MISMATCH")
        # Partial current_digests (e.g. code alone) MUST NOT pass!
        self.assertEqual(
            self.code_of(cred, current_digests={"code": ep.layer_digests(self.freeze["code_digest_layers"])}),
            "E_DIGEST_MISMATCH",
        )
        full_current = dict(self.freeze["digests"])
        self.verify(cred, current_digests=full_current)
        for omit in ("plan", "params", "assets", "weights", "references", "device", "runtime"):
            incomplete = {k: v for k, v in full_current.items() if k != omit}
            self.assertEqual(self.code_of(cred, current_digests=incomplete), "E_DIGEST_MISMATCH", omit)
        incomplete_eng = {k: v for k, v in full_current.items() if k not in ("engine", "engines")}
        self.assertEqual(self.code_of(cred, current_digests=incomplete_eng), "E_DIGEST_MISMATCH")
        self.assertEqual(self.code_of(cred, freeze_manifest_sha256="8" * 64), "E_FREEZE_MISMATCH")
        self.assertEqual(self.code_of(self.retag(cred, preparation_verification_ids=["x", "y"])), "E_PREP_IDS")
        self.assertEqual(self.code_of(self.retag(cred, preparation_verification_ids=["quick-run-1", "quick-run-1"])), "E_PREP_IDS")

    def test_simulated_and_pilot_execution_env_isolation(self):
        sim_cred = self.credential(simulated=True, execution_env="formal")
        self.assertEqual(sim_cred["execution_env"], "simulation")
        self.assertTrue(sim_cred["simulated"])
        self.assertFalse(sim_cred["authorizes_real_device"])
        self.assertEqual(self.code_of(sim_cred), "E_SIMULATED_CREDENTIAL_REJECTED")
        # Even forging authorizes_real_device=True on a simulated cred is rejected
        forged_sim = self.retag(sim_cred, authorizes_real_device=True)
        self.assertEqual(self.code_of(forged_sim), "E_SIMULATED_CREDENTIAL_REJECTED")
        # Pilot credential forces execution_env="pilot", authorizes_real_device=False
        pilot_cred = self.credential(profile="pilot")
        self.assertEqual(pilot_cred["execution_env"], "pilot")
        self.assertFalse(pilot_cred["simulated"])
        self.assertFalse(pilot_cred["authorizes_real_device"])
        self.assertEqual(self.code_of(pilot_cred), "E_PILOT_REJECTED")
        # Explicit opt-in require_formal_real_device=False allows offline inspection of sim_cred only
        self.assertEqual(self.verify(sim_cred, require_formal_real_device=False)["execution_env"], "simulation")

    def test_evidence_must_exist_match_and_not_be_stub(self):
        cred = self.credential()
        (self.vdir / "steps/V3.json").write_text("{}", encoding="utf-8")
        self.assertEqual(self.code_of(cred), "E_EVIDENCE")
        (self.vdir / "steps/V3.json").unlink()
        self.assertEqual(self.code_of(cred), "E_EVIDENCE")
        # Restore steps/V3.json and test raw evidence_refs tampering, missing, empty, and bare PASS stub
        write(self.vdir / "steps/V3.json", json.dumps({"step": "V3", "detail": {"checked": True}}))
        no_refs = self.credential(evidence_refs=[])
        self.assertEqual(self.code_of(no_refs), "E_EVIDENCE")
        cred2 = self.credential()
        # Tamper raw file
        (self.vdir / "raw/V2_raw.json").write_text('{"tampered": true}', encoding="utf-8")
        self.assertEqual(self.code_of(cred2), "E_EVIDENCE")
        # Delete raw file
        (self.vdir / "raw/V2_raw.json").unlink()
        self.assertEqual(self.code_of(cred2), "E_EVIDENCE")
        # Forged bare {"status":"PASS"} stub WITH matching size & sha256 MUST still be rejected!
        stub_path = write(self.vdir / "raw/V1_stub.json", '{"status":"PASS"}')
        stub_ref = [{
            "relpath": "raw/V1_stub.json",
            "size_bytes": stub_path.stat().st_size,
            "sha256": ep.sha256_file(stub_path),
            "step": "V1",
            "raw_artifact": True,
        }]
        stub_cred = self.credential(evidence_refs=stub_ref)
        self.assertEqual(self.code_of(stub_cred), "E_EVIDENCE_STUB")

    def test_author_exceptions_are_validated_not_generated(self):
        legacy = {"exception_id": "ex-1", "date": "2026-12-16", "asset": "aca_Q1_sparse", "reference_sha256": SHA,
                  "original_failure_value": 0.07, "reason": "author accepted IEEE reference", "scope": ["aca_Q1_sparse"],
                  "approved_by": "author", "origin": "author"}
        canonical = {
            "exception_id": "ex-2", "decided_date": "2026-12-16", "asset_ids": ["aca_Q1_sparse"],
            "backends": ["cpu_fp32"], "reference_sha256": SHA,
            "original_failure": {"delta_mae_m": 0.07}, "rationale": "author accepted haiqin IEEE fp32 ref",
            "scope": "aca_Q1_sparse/cpu_fp32", "authored_by": "primary_author", "origin": "author_manual",
        }
        cred = self.credential(author_exceptions=[legacy, canonical])
        verified = self.verify(cred)
        self.assertEqual([e["exception_id"] for e in verified["author_exceptions"]], ["ex-1", "ex-2"])
        for name, bad in {
            "script origin": {**legacy, "origin": "script"},
            "auto origin": {**canonical, "origin": "auto"},
            "bundle_manifest origin": {**canonical, "origin": "bundle_manifest"},
            "automated author": {**canonical, "authored_by": "script"},
            "wildcard asset": {**canonical, "asset_ids": ["*"]},
            "wildcard backend": {**canonical, "backends": ["*"]},
            "missing backends canonical": {k: v for k, v in canonical.items() if k != "backends"},
            "no date": {k: v for k, v in legacy.items() if k != "date"},
            "bad date": {**legacy, "date": "16/12/2026"},
            "invalid calendar date": {**canonical, "decided_date": "2026-02-30"},
            "bad hash": {**legacy, "reference_sha256": "xyz"},
            "empty reason": {**legacy, "reason": ""},
            "extra": {**legacy, "auto": True},
        }.items():
            with self.subTest(name):
                with self.assertRaises(ep.CredentialError) as ctx:
                    ep.validate_exception(bad)
                self.assertEqual(ctx.exception.code, "E_EXCEPTION_INVALID")
        forged = self.retag(self.credential(), author_exceptions=[{**legacy, "origin": "script"}])
        self.assertEqual(self.code_of(forged), "E_EXCEPTION_INVALID")

    def test_schema_violations_and_unreadable(self):
        cred = self.credential()
        self.assertEqual(self.code_of(self.retag(cred, surprise=1)), "E_CRED_SCHEMA")
        missing = {k: v for k, v in cred.items() if k != "checks"}
        self.assertEqual(self.code_of(missing), "E_CRED_SCHEMA")
        self.assertEqual(self.code_of(self.tmp / "nope.json"), "E_CRED_UNREADABLE")

    def test_author_confirmation(self):
        good = {
            "schema": ep.AUTHOR_CONFIRMATION_SCHEMA,
            "mode": "15W",
            "utc": ep.utc_text(self.now),
            "confirmed_by": "primary_author",
            "origin": "author_manual",
            "r2_id": R2_ID,
            "plan_id": self.plan["plan_id"],
            "verification_id": "verify-0001",
            "allowed_keys_digest": ep.keys_digest(ep.expand_keys(self.plan, "15W")),
            "device_state_ref": {
                "description": "nvpmodel -q: 2",
                "path": str(self.state_file),
                "sha256": self.state_sha,
            },
        }
        res = ep.validate_author_confirmation(
            good, mode="15W", now=self.now, r2_id=R2_ID, plan_id=self.plan["plan_id"],
            verification_id="verify-0001", allowed_keys_digest=good["allowed_keys_digest"],
            purpose="formal_run",
        )
        self.assertEqual(res["mode"], "15W")
        for missing_req in ("r2_id", "plan_id", "verification_id", "allowed_keys_digest"):
            with self.subTest(formal_run_missing=missing_req):
                dropped = {k: v for k, v in good.items() if k != missing_req}
                with self.assertRaises(ep.CredentialError) as ctx:
                    ep.validate_author_confirmation(dropped, mode="15W", now=self.now, purpose="formal_run")
                self.assertEqual(ctx.exception.code, "E_CONFIRM_BINDING")
        for code, data, kw in (
                ("E_CONFIRM_MODE", good, {"mode": "10W"}),
                ("E_CONFIRM_STALE", {**good, "utc": ep.utc_text(self.now - timedelta(days=2))}, {}),
                ("E_CONFIRM_FUTURE", {**good, "utc": ep.utc_text(self.now + timedelta(hours=2))}, {}),
                ("E_CONFIRM_ORIGIN", {**good, "origin": "auto"}, {}),
                ("E_CONFIRM_ORIGIN", {**good, "confirmed_by": "script"}, {}),
                ("E_CONFIRM_BINDING", good, {"r2_id": "other-r2-id"}),
                ("E_CONFIRM_BINDING", good, {"plan_id": "1" * 64}),
                ("E_CONFIRM_BINDING", good, {"verification_id": "verify-9999"}),
                ("E_CONFIRM_BINDING", good, {"allowed_keys_digest": "2" * 64}),
                ("E_CONFIRM_DEVICE_STATE", {**good, "device_state_ref": {"description": "no file"}}, {}),
                ("E_CONFIRM_DEVICE_STATE", {**good, "device_state_ref": {
                    "description": "missing", "path": str(self.tmp / "missing.txt"), "sha256": self.state_sha}}, {}),
                ("E_CONFIRM_DEVICE_STATE", {**good, "device_state_ref": {
                    "description": "bad sha", "path": str(self.state_file), "sha256": "0" * 64}}, {}),
                ("E_CONFIRM_SCHEMA", {k: v for k, v in good.items() if k != "confirmed_by"}, {}),
                ("E_CONFIRM_SCHEMA", {**good, "extra": 1}, {})):
            with self.subTest((code, kw)):
                with self.assertRaises(ep.CredentialError) as ctx:
                    ep.validate_author_confirmation(data, **{"mode": "15W", "now": self.now, **kw})
                self.assertEqual(ctx.exception.code, code)


class ThreeEndTests(unittest.TestCase):
    def test_pass_missing_extra_and_mismatch(self):
        sealed = {"files": {"a": {"sha256": "1" * 64, "size": 3}, "b": {"sha256": "2" * 64, "size": 4}}}
        same = json.loads(json.dumps(sealed))
        self.assertEqual(ep.three_end_verify(same, same, sealed)["status"], "PASS")
        local = {"a": "1" * 64}                                               # missing b (bare-hash form)
        haiqin = {"files": {**sealed["files"], "z": {"sha256": "3" * 64, "size": 1}}}   # extra z
        report = ep.three_end_verify(local, haiqin, sealed)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["missing"]["local"], ["b"])
        self.assertEqual(report["extra"]["haiqin"], ["z"])
        bad = {"files": {"a": {"sha256": "9" * 64, "size": 3}, "b": sealed["files"]["b"]}}
        report = ep.three_end_verify(sealed, bad, sealed)
        self.assertEqual([m["path"] for m in report["mismatched"]], ["a"])
        sized = {"files": {"a": {"sha256": "1" * 64, "size": 99}, "b": sealed["files"]["b"]}}
        self.assertEqual(ep.three_end_verify(sealed, sized, sealed)["status"], "FAIL")
        with self.assertRaises(ValueError):
            ep.three_end_verify(sealed, sealed, sealed, reference="mars")


# ---------------------------------------------------------------------------
def _grab_lock(path: str, index: int, queue) -> None:       # top level so "spawn" can import it
    lock = ep.ExclusiveLock(path, run_id="mp-run", session=f"proc-{index}")
    try:
        lock.acquire()
    except ep.LockError as exc:
        queue.put((index, exc.code))
        return
    queue.put((index, "OK"))
    import time as _time
    _time.sleep(1.0)                                          # hold while the others try
    lock.release(0)


class FakeProbe(ep.ProcessProbe):
    def __init__(self, alive=False, boot="boot-1", start="jiffies:1"):
        self.alive, self.boot, self.start = alive, boot, start

    def exists(self, pid): return self.alive
    def start_identity(self, pid): return self.start
    def boot_id(self): return self.boot
    def process_group(self, pid): return 4242


class LockTests(TempCase):
    def lock(self, probe=None, run_id="run-1", name="a.lock"):
        return ep.ExclusiveLock(self.tmp / name, run_id=run_id, session="s", probe=probe or ep.DEFAULT_PROBE)

    def test_record_contains_identity_fields_and_release_archives_exit_code(self):
        held = self.lock().acquire()
        record = json.loads((self.tmp / "a.lock").read_text(encoding="utf-8"))
        for field in ("run_id", "session", "pid", "pgid", "start_identity", "boot_id", "exit_code", "acquired_utc", "t_mono_ns"):
            self.assertIn(field, record)
        self.assertEqual(record["pid"], os.getpid())
        self.assertEqual(record["run_id"], "run-1")
        archive = held.release(7)
        self.assertFalse((self.tmp / "a.lock").exists())
        self.assertEqual(json.loads(archive.read_text(encoding="utf-8"))["exit_code"], 7)
        self.lock(name="a.lock").acquire().release(0)

    def test_live_holder_is_never_preempted(self):
        first = self.lock().acquire()
        for flag in (False, True):
            with self.assertRaises(ep.LockError) as ctx:
                self.lock(run_id="run-2").acquire(reclaim_other_boot=flag)
            self.assertEqual(ctx.exception.code, "LOCK_HELD")
        with self.assertRaises(ep.LockError) as ctx:
            first.acquire()
        self.assertEqual(ctx.exception.code, "LOCK_REENTRANT")
        first.release(0)

    def test_stale_requires_dead_pid_and_same_boot(self):
        write(self.tmp / "a.lock", json.dumps({"pid": 999999, "boot_id": "boot-1", "start_identity": "jiffies:1"}))
        taken = self.lock(FakeProbe(alive=False, boot="boot-1")).acquire()
        self.assertEqual(json.loads((self.tmp / "a.lock").read_text(encoding="utf-8"))["run_id"], "run-1")
        self.assertEqual(len(list(self.tmp.glob("a.lock.stale.*"))), 1)           # old record kept
        taken.release(0)

    def test_other_boot_pid_reuse_and_unverifiable_cases(self):
        write(self.tmp / "b.lock", json.dumps({"pid": 5, "boot_id": "old-boot", "start_identity": "jiffies:1"}))
        with self.assertRaises(ep.LockError) as ctx:
            self.lock(FakeProbe(boot="new-boot"), name="b.lock").acquire()
        self.assertEqual(ctx.exception.code, "LOCK_FOREIGN_BOOT")
        self.lock(FakeProbe(boot="new-boot"), name="b.lock").acquire(reclaim_other_boot=True).release(0)
        write(self.tmp / "c.lock", json.dumps({"pid": 5, "boot_id": "boot-1", "start_identity": "jiffies:1"}))
        reused = FakeProbe(alive=True, boot="boot-1", start="jiffies:999")          # same PID, different process
        self.lock(reused, name="c.lock").acquire().release(0)
        write(self.tmp / "d.lock", json.dumps({"pid": 5, "boot_id": "boot-1", "start_identity": "jiffies:1"}))
        with self.assertRaises(ep.LockError) as ctx:
            self.lock(FakeProbe(alive=True, boot="boot-1", start="jiffies:1"), name="d.lock").acquire()
        self.assertEqual(ctx.exception.code, "LOCK_HELD")
        for junk in ("", "not json", "[]", json.dumps({"pid": "x"})):
            write(self.tmp / "e.lock", junk)
            with self.assertRaises(ep.LockError) as ctx:
                self.lock(name="e.lock").acquire()
            self.assertEqual(ctx.exception.code, "LOCK_UNVERIFIABLE")
            (self.tmp / "e.lock").unlink()

    def test_real_process_holder_live_then_dead(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            probe = ep.DEFAULT_PROBE
            holder = {"schema": ep.LOCK_SCHEMA, "pid": child.pid, "pgid": probe.process_group(child.pid),
                      "start_identity": probe.start_identity(child.pid), "boot_id": probe.boot_id()}
            write(self.tmp / "r.lock", json.dumps(holder))
            self.assertEqual(self.lock(name="r.lock").inspect(), "live")
            with self.assertRaises(ep.LockError) as ctx:
                self.lock(name="r.lock").acquire()
            self.assertEqual(ctx.exception.code, "LOCK_HELD")
        finally:
            child.kill()
            child.wait()
        self.assertEqual(self.lock(name="r.lock").inspect(), "stale")
        self.lock(name="r.lock").acquire().release(0)

    def test_two_threads_exactly_one_writer(self):
        results, barrier = [], threading.Barrier(6)

        def worker(i):
            lock = ep.ExclusiveLock(self.tmp / "t.lock", run_id=f"r{i}", session=f"s{i}")
            barrier.wait()
            try:
                lock.acquire()
                results.append("OK")
                threading.Event().wait(0.3)
                lock.release(0)
            except ep.LockError as exc:
                results.append(exc.code)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(results.count("OK"), 1, results)
        self.assertEqual(set(results) - {"OK"}, {"LOCK_HELD"})

    def test_concurrent_processes_exactly_one_writer(self):
        ctx = multiprocessing.get_context("spawn")
        queue = ctx.Queue()
        procs = [ctx.Process(target=_grab_lock, args=(str(self.tmp / "m.lock"), i, queue)) for i in range(3)]
        [p.start() for p in procs]
        outcomes = [queue.get(timeout=20)[1] for _ in procs]
        [p.join(20) for p in procs]
        self.assertEqual(outcomes.count("OK"), 1, outcomes)
        self.assertEqual(set(outcomes) - {"OK"}, {"LOCK_HELD"})

    def test_terminate_only_the_recorded_task_process(self):
        sent = []
        pg_sent = []
        record = {"pid": 4321, "start_identity": "jiffies:1", "pgid": 4242, "boot_id": "boot-1"}
        probe = FakeProbe(alive=True, boot="boot-1", start="jiffies:1")
        self.assertEqual(ep.terminate_owned_processes(record, probe=probe, sender=lambda p, s: sent.append((p, s))), [4321])
        self.assertEqual(sent, [(4321, 15)])
        # Process-group termination with start_ticks & boot_id match
        tick_rec = {"pid": 4321, "start_ticks": "1", "pgid": 4242, "boot_id": "boot-1"}
        self.assertEqual(
            ep.terminate_owned_processes(tick_rec, probe=probe, group_sender=lambda g, s: pg_sent.append((g, s))),
            [4321],
        )
        self.assertEqual(pg_sent, [(4242, 15)])
        # Wrong boot_id, missing boot_id, reused start_identity, dead process, wrong pgid -> never signalled
        for bad_rec, p_obj in (
            (record, FakeProbe(alive=True, boot="boot-1", start="jiffies:2")),
            (record, FakeProbe(alive=False, boot="boot-1", start="jiffies:1")),
            (record, FakeProbe(alive=True, boot="boot-2", start="jiffies:1")),
            ({"pid": 4321, "start_identity": "jiffies:1", "pgid": 4242}, probe),
            ({**record, "pgid": 9999}, probe),
            ({"pid": os.getpid(), "start_identity": "jiffies:1", "boot_id": "boot-1"}, probe),
            ({"pid": 1, "start_identity": "jiffies:1", "boot_id": "boot-1"}, probe),
        ):
            self.assertEqual(
                ep.terminate_owned_processes(bad_rec, probe=p_obj, sender=lambda p, s: sent.append((p, s))),
                [],
            )
        self.assertEqual(len(sent), 1)
        # Real process group termination (start_new_session=True)
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        try:
            real_probe = ep.DEFAULT_PROBE
            holder = {
                "pid": child.pid,
                "pgid": real_probe.process_group(child.pid),
                "start_identity": real_probe.start_identity(child.pid),
                "boot_id": real_probe.boot_id(),
            }
            self.assertEqual(ep.terminate_owned_processes(holder, probe=real_probe), [child.pid])
            child.wait(timeout=10)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


# ---------------------------------------------------------------------------
class ResumeTests(TempCase):
    def setUp(self):
        super().setUp()
        self.root = make_project(self.tmp / "p")
        self.plan = make_plan(modes=("15W",), selection={"config_ids": ["cpk_full"], "rounds": [1]})
        plan_path = write(self.tmp / "plan.json", json.dumps(self.plan))
        self.freeze = ep.build_freeze_manifest(
            project_root=self.root, plan=self.plan, plan_files={"plan": plan_path}, parameter_files={},
            input_signatures={"a": 1}, weights={"w": SHA}, references={"r": SHA}, engines={"e": SHA},
            environment={"device": {"d": 1}, "runtime": {"r": 1}}, preparation_validations=prep_validations())
        self.run_id = "run-20261216-0001"
        self.run_dir = self.tmp / "run" / self.run_id / "15W"
        self.binding = ep.build_binding(run_id=self.run_id, r2_id=R2_ID, plan=self.plan, freeze_manifest=self.freeze)
        self.expected = [list(k) for k in ep.order_keys(self.plan, "15W")]
        self.record = ep.RunRecord(self.run_dir)
        self.record.write_manifest(run_id=self.run_id, mode="15W", plan=self.plan, verification_id="verify-0001",
                                   binding=self.binding, expected_keys=self.expected)
        self.record.write_first_check({"probe": {"mode": "15W"}})

    def complete(self, keys, segment=None, sha_override=None):
        segment = segment or self.record.begin_segment()
        index = {}
        for key in keys:
            name = ep.key_name(key)
            sha = ep.write_once_json(self.run_dir / "results" / f"{name}.json", {"key": key})
            index[name] = {"key": key, "valid": True, "status": "PASS", "result_relpath": f"results/{name}.json",
                           "result_sha256": sha_override or sha}
        self.record.record_results_index(segment, index)
        return segment

    def resume(self, **kw):
        kwargs = dict(resume_run_id=self.run_id, mode="15W", plan=self.plan, current_binding=self.binding,
                      expected_keys=self.expected)
        kwargs.update(kw)
        return ep.check_resume(self.run_dir, **kwargs)

    def code_of(self, **kw):
        with self.assertRaises(ep.ResumeError) as ctx:
            self.resume(**kw)
        return ctx.exception.code

    def test_resume_skips_only_verified_keys(self):
        self.assertEqual(len(self.resume()["todo"]), len(self.expected))
        self.complete(self.expected[:3])
        decision = self.resume()
        self.assertEqual(decision["completed"], 3)
        self.assertEqual(decision["todo"], self.expected[3:])
        self.assertEqual(decision["skip"], sorted(ep.key_name(k) for k in self.expected[:3]))

    def test_every_binding_field_must_match(self):
        self.complete(self.expected[:1])
        mutations = {"batch": {"run_id": self.run_id, "r2_id": "other-r2-id"}, "plan": "1" * 64,
                     "code": {"numeric": "1" * 64}, "environment": {"device": "1" * 64},
                     "assets": {"inputs": "1" * 64}, "references": "1" * 64, "engines": "1" * 64, "policy": "1" * 64}
        self.assertEqual(set(mutations), set(ep.BINDING_FIELDS))
        for field, value in mutations.items():
            with self.subTest(field):
                self.assertEqual(self.code_of(current_binding={**self.binding, field: value}), "E_RESUME_BINDING")

    def test_policy_binding_follows_plan_parameters(self):
        body = {k: v for k, v in self.plan.items() if k not in ("plan_id", "schema")}
        body["warmup"] = {**body["warmup"], "windows": 50}
        other = ep.finalize_plan(body)
        binding = ep.build_binding(run_id=self.run_id, r2_id=R2_ID, plan=other, freeze_manifest=self.freeze)
        self.assertNotEqual(binding["policy"], self.binding["policy"])

    def test_cross_batch_mode_kind_and_sealed(self):
        self.assertEqual(self.code_of(resume_run_id="run-20261216-0002"), "E_RESUME_CROSS_BATCH")
        self.assertEqual(self.code_of(mode="10W"), "E_RESUME_MODE")
        pilot_plan = make_plan(kind="pilot")
        self.assertEqual(self.code_of(plan=pilot_plan), "E_RESUME_KIND")
        self.assertEqual(self.code_of(expected_keys=self.expected[:-1]), "E_RESUME_KEYSET")
        with self.assertRaises(ep.ResumeError) as ctx:
            ep.check_resume(self.tmp / "nothing", resume_run_id=self.run_id, mode="15W", plan=self.plan,
                            current_binding=self.binding, expected_keys=self.expected)
        self.assertEqual(ctx.exception.code, "E_RESUME_NO_RUN")
        self.record.seal()
        self.assertEqual(self.code_of(), "E_RESUME_SEALED")

    def test_modified_manifest_rejected_even_if_binding_would_match(self):
        path = self.run_dir / "run_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["expected_count"] += 1
        path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(self.code_of(), "E_RESUME_MANIFEST_TAMPERED")

    def test_duplicate_valid_key_extra_key_and_result_hash(self):
        self.complete(self.expected[:1])
        self.complete(self.expected[:1])                                  # same valid key again in a new segment
        self.assertEqual(self.code_of(), "E_RESUME_DUP_KEY")

    def test_extra_key_and_hash_mismatch(self):
        extra = ["15W", 9, "latency", "cpu1", "ghost"]
        self.complete([extra])
        self.assertEqual(self.code_of(), "E_RESUME_EXTRA_KEY")

    def test_result_file_hash_mismatch_blocks_skip(self):
        self.complete(self.expected[:2])
        victim = self.run_dir / "results" / f"{ep.key_name(self.expected[0])}.json"
        victim.write_text('{"tampered": true}', encoding="utf-8")
        self.assertEqual(self.code_of(), "E_RESUME_RESULT_HASH")
        victim.unlink()
        self.assertEqual(self.code_of(), "E_RESUME_RESULT_HASH")

    def test_invalid_attempts_are_not_skipped(self):
        segment = self.record.begin_segment()
        name = ep.key_name(self.expected[0])
        self.record.record_results_index(segment, {name: {"key": self.expected[0], "valid": False, "status": "INVALID"}})
        decision = self.resume()
        self.assertEqual(decision["completed"], 0)
        self.assertEqual(len(decision["todo"]), len(self.expected))

    def test_resume_events_are_appended_and_history_never_rewritten(self):
        first_check = (self.run_dir / "first_check.json").read_bytes()
        manifest = (self.run_dir / "run_manifest.json").read_bytes()
        first = ep.record_resume_event(self.run_dir, {"action": "resume"}, environment={"mode": "15W", "temp_c": 41})
        second = ep.record_resume_event(self.run_dir, {"action": "resume"}, environment={"mode": "15W", "temp_c": 43})
        self.assertEqual((first["seq"], second["seq"]), (1, 2))
        lines = (self.run_dir / "resume_environment.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(line)["environment"]["temp_c"] for line in lines], [41, 43])
        self.assertEqual((self.run_dir / "first_check.json").read_bytes(), first_check)
        self.assertEqual((self.run_dir / "run_manifest.json").read_bytes(), manifest)
        with self.assertRaises(ep.PublishError) as ctx:
            self.record.write_first_check({"probe": {"mode": "10W"}})        # re-check must not overwrite the first
        self.assertEqual(ctx.exception.code, "E_RECORD_EXISTS")
        self.assertEqual((self.run_dir / "first_check.json").read_bytes(), first_check)

    def test_three_states_are_recorded_separately_per_segment(self):
        seg = self.record.begin_segment()
        self.record.record_measurement_exit(seg, 137, {"why": "oom"})
        self.assertEqual(self.record.summary()["audit_exit_code"], None)
        self.record.record_audit_exit(seg, 1, {"defects": ["x"]})
        self.record.record_scientific_verdict(seg, "PARTIAL")
        names = sorted(p.name for p in (self.run_dir / "segments/seg_001").iterdir())
        self.assertEqual(names, ["audit_exit.json", "measurement_exit.json", "scientific_verdict.json"])
        summary = self.record.summary()
        self.assertEqual((summary["measurement_exit_code"], summary["audit_exit_code"], summary["scientific_verdict"]),
                         (137, 1, "PARTIAL"))
        with self.assertRaises(ep.PublishError):
            self.record.record_measurement_exit(seg, 0)                        # history of segment 1 is immutable
        seg2 = self.record.begin_segment()
        self.record.record_measurement_exit(seg2, 0)
        self.assertEqual(self.record.summary()["measurement_exit_code"], 0)
        self.assertEqual(self.record.read_segment(seg)["measurement_exit"]["exit_code"], 137)
        with self.assertRaises(ep.PublishError) as ctx:
            self.record.record_scientific_verdict(seg2, "MAYBE")
        self.assertEqual(ctx.exception.code, "E_BAD_VERDICT")


def _sample_task(task_id: str, **overrides):
    task = {
        "task_id": task_id,
        "phase": "memory_startup",
        "profile": "pilot",
        "tier": "minimal",
        "experiment_kind": "memory_startup",
        "mode": "15W",
        "config_id": "cpk_full",
        "backend": "cpu1",
        "loader": "deploy_loader",
        "variant": "fresh_process",
        "round": 1,
        "repeat": 1,
        "order": 0,
        "window_indices": [0, 1, 2],
        "warmup_policy": {"windows": 20, "min_seconds": 5.0},
        "telemetry_policy": {"memory_interval_ms": 20.0},
        "calibration_parameters": {"pulse_mib": 128},
        "dependencies": [],
        "expected_outputs": [f"pilot/{task_id}.json"],
        "estimated_seconds": 120.0,
        "max_seconds": 300.0,
        "estimate_basis": "r1_measured",
        "stop_conditions": ["budget_item"],
    }
    task.update(overrides)
    return task


class TaskManifestTests(TempCase):
    def _pilot_plan_with_manifest(self, tasks, *, as_object=False, **overrides):
        tm = {"schema": ep.TASK_MANIFEST_SCHEMA, "version": "2.0", "tasks": tasks,
              "manual_mode_switch_wait_s": 900.0} if as_object else tasks
        return make_plan(kind="pilot", modes=("15W", "10W"), task_manifest=tm, **overrides)

    def test_valid_manifest_list_and_object_and_bartlett_gpu_last(self):
        tasks = [
            _sample_task("t-bartlett-gpu", config_id="bartlett", backend="gpu_native", order=0,
                         estimated_seconds=300.0, max_seconds=600.0, estimate_basis="pending_hardware_confirm"),
            _sample_task("t-cpk-cpu1", config_id="cpk_full", backend="cpu1", order=1,
                         estimated_seconds=120.0, max_seconds=240.0, estimate_basis="r1_measured"),
            _sample_task("t-precheck", phase="precheck", config_id="-", backend="-", order=0, round=0,
                         estimated_seconds=60.0, max_seconds=120.0, tier="recommended", estimate_basis="formula_estimate"),
            _sample_task("t-cond", config_id="aca_sparse", backend="cpu1", order=2, tier="conditional",
                         estimated_seconds=90.0, max_seconds=180.0, estimate_basis="formula_estimate"),
            _sample_task("t-10w-cpk", mode="10W", config_id="cpk_full", backend="cpu1", order=0,
                         estimated_seconds=150.0, max_seconds=300.0, estimate_basis="r1_measured"),
        ]
        for as_obj in (False, True):
            plan = self._pilot_plan_with_manifest(tasks, as_object=as_obj)
            expanded_all = ep.expand_tasks(plan, "15W", profile="pilot", include_conditional=True)
            mem_tasks = [t for t in expanded_all if t["phase"] == "memory_startup" and t["round"] == 1]
            self.assertEqual([t["task_id"] for t in mem_tasks], ["t-cpk-cpu1", "t-cond", "t-bartlett-gpu"])
            self.assertTrue(mem_tasks[-1]["post_exit_recheck"])
            self.assertIn("memory_baseline", mem_tasks[-1]["post_exit_checks"])
            self.assertIn("temperature_baseline", mem_tasks[-1]["post_exit_checks"])
            no_cond = ep.expand_tasks(plan, "15W", profile="pilot", include_conditional=False)
            self.assertNotIn("t-cond", [t["task_id"] for t in no_cond])
            # CSV export matches expand_tasks 1-to-1
            csv_path = self.tmp / f"expected_{as_obj}.csv"
            exported = ep.export_expected_csv(plan, "15W", csv_path, profile="pilot", include_conditional=True)
            self.assertEqual([t["task_id"] for t in exported], [t["task_id"] for t in expanded_all])
            import csv as _csv
            with open(csv_path, "r", encoding="utf-8", newline="") as fh:
                rows = list(_csv.DictReader(fh))
            self.assertEqual([r["task_id"] for r in rows], [t["task_id"] for t in expanded_all])
            self.assertEqual(rows[-1]["post_exit_recheck"] if rows[-1]["task_id"] == "t-bartlett-gpu" else
                             next(r["post_exit_recheck"] for r in rows if r["task_id"] == "t-bartlett-gpu"), "true")

    def test_budget_computed_from_single_source_with_mode_switches_and_basis(self):
        tasks = [
            _sample_task("t1", mode="15W", tier="minimal", estimated_seconds=100.0, max_seconds=200.0,
                         estimate_basis="r1_measured"),
            _sample_task("t2", mode="15W", tier="recommended", estimated_seconds=50.0, max_seconds=100.0,
                         estimate_basis="formula_estimate"),
            _sample_task("t3", mode="15W", tier="conditional", estimated_seconds=25.0, max_seconds=50.0,
                         estimate_basis="pending_hardware_confirm"),
            _sample_task("t4", mode="10W", tier="minimal", estimated_seconds=120.0, max_seconds=240.0,
                         estimate_basis="r1_measured"),
        ]
        plan = self._pilot_plan_with_manifest(tasks, as_object=True)
        budget = ep.compute_plan_budget(plan)
        self.assertEqual(budget["minimal_s"], 220.0)
        self.assertEqual(budget["recommended_s"], 270.0)
        self.assertEqual(budget["conditional_s"], 295.0)
        self.assertEqual(budget["manual_mode_switch_count"], 1)
        self.assertEqual(budget["manual_mode_switch_wait_s"], 900.0)
        self.assertEqual(budget["worst_case_s"], 590.0 + 900.0)
        self.assertTrue(budget["has_pending_hardware_confirm"])
        self.assertEqual(budget["by_mode"]["15W"]["minimal_s"], 100.0)
        self.assertEqual(budget["by_mode"]["15W"]["recommended_s"], 150.0)
        self.assertEqual(budget["by_mode"]["15W"]["conditional_s"], 175.0)
        self.assertEqual(budget["by_estimate_basis"]["r1_measured"]["task_count"], 2)
        self.assertEqual(budget["by_estimate_basis"]["pending_hardware_confirm"]["task_count"], 1)
        # Single-mode budget has 0 switches
        b15 = ep.compute_plan_budget(plan, mode="15W")
        self.assertEqual(b15["manual_mode_switch_count"], 0)
        self.assertEqual(b15["manual_mode_switch_wait_s"], 0.0)

    def test_per_mode_hard_cap_and_bundle_dir_contract(self):
        tasks = [
            _sample_task("t-15w-1", mode="15W", tier="minimal", estimated_seconds=1250.0, max_seconds=1500.0),
            _sample_task("t-15w-2", mode="15W", tier="minimal", estimated_seconds=1250.0, max_seconds=1500.0),
            _sample_task("t-15w-3", mode="15W", tier="minimal", estimated_seconds=1250.0, max_seconds=1500.0),
            _sample_task("t-15w-4", mode="15W", tier="minimal", estimated_seconds=1250.0, max_seconds=1500.0),
            _sample_task("t-10w-1", mode="10W", tier="minimal", estimated_seconds=1250.0, max_seconds=1300.0),
            _sample_task("t-10w-2", mode="10W", tier="minimal", estimated_seconds=1250.0, max_seconds=1300.0),
            _sample_task("t-10w-3", mode="10W", tier="minimal", estimated_seconds=1250.0, max_seconds=1300.0),
            _sample_task("t-10w-4", mode="10W", tier="minimal", estimated_seconds=1250.0, max_seconds=1300.0),
        ]
        base_body = ep.r1_default_plan_body(synthetic_rows(), r2_id=R2_ID, kind="pilot", modes=("15W", "10W"))
        base_body["budget"] = {
            "per_item_max_s": 1800.0,
            "total_max_s": 7200.0,
            "total_max_s_by_mode": {"15W": 7200.0, "10W": 5400.0},
            "disk_max_bytes": 50 * 1024 ** 3,
            "safety_margin_frac": 0.2,
            "credential_ttl_s": 86400,
        }
        base_body["bundle_dir"] = "/opt/jetson/r2_bundle"
        base_body["task_manifest"] = tasks
        plan = ep.finalize_plan(base_body)
        self.assertEqual(ep.mode_hard_cap_s(plan, "15W"), 7200.0)
        self.assertEqual(ep.mode_hard_cap_s(plan, "10W"), 5400.0)
        b15 = ep.compute_plan_budget(plan, mode="15W")
        b10 = ep.compute_plan_budget(plan, mode="10W")
        both = ep.compute_plan_budget(plan)
        self.assertEqual(b15["cap_s"], 7200.0)
        self.assertTrue(b15["within_cap"])      # 5000 * 1.2 = 6000 <= 7200
        self.assertEqual(b10["cap_s"], 5400.0)
        self.assertFalse(b10["within_cap"])     # 5000 * 1.2 = 6000 > 5400
        self.assertEqual(both["by_mode"]["15W"]["cap_s"], 7200.0)
        self.assertEqual(both["by_mode"]["10W"]["cap_s"], 5400.0)
        self.assertEqual(both["total_cap_s"], 12600.0)
        self.assertFalse(both["within_cap"])
        # Reject task max_seconds > per_item_max_s
        bad_item_body = copy.deepcopy(base_body)
        bad_item_body["task_manifest"] = [
            _sample_task("t-over", mode="15W", estimated_seconds=100.0, max_seconds=2500.0),
        ]
        with self.assertRaises(ep.PlanValidationError) as ctx:
            ep.finalize_plan(bad_item_body)
        self.assertEqual(ctx.exception.code, "E_PLAN_BUDGET")
        # Reject invalid mode key or cap < per_item_max_s
        bad_mode_body = copy.deepcopy(base_body)
        bad_mode_body["budget"]["total_max_s_by_mode"] = {"20W": 7200.0}
        with self.assertRaises(ep.PlanError) as ctx:
            ep.finalize_plan(bad_mode_body)
        self.assertEqual(ctx.exception.code, "E_PLAN_SCHEMA")
        bad_small_body = copy.deepcopy(base_body)
        bad_small_body["budget"]["total_max_s_by_mode"] = {"10W": 100.0}
        with self.assertRaises(ep.PlanError) as ctx:
            ep.finalize_plan(bad_small_body)
        self.assertEqual(ctx.exception.code, "E_PLAN_SCHEMA")

    def test_multimode_bartlett_order_groups_by_mode_phase_round(self):
        tasks = [
            _sample_task("t-15-cpk", mode="15W", phase="memory_startup", round=1, config_id="cpk_full", backend="cpu1"),
            _sample_task("t-15-bart", mode="15W", phase="memory_startup", round=1, config_id="bartlett", backend="gpu_native"),
            _sample_task("t-10-cpk", mode="10W", phase="memory_startup", round=1, config_id="cpk_full", backend="cpu1"),
            _sample_task("t-10-bart", mode="10W", phase="memory_startup", round=1, config_id="bartlett", backend="gpu_native"),
        ]
        plan = make_plan(kind="pilot", modes=("15W", "10W"), task_manifest=tasks)
        combined = ep.expand_tasks(plan, "15W") + ep.expand_tasks(plan, "10W")
        ids = [t["task_id"] for t in combined]
        # Combined 15W + 10W list MUST pass (10W tasks following 15W Bartlett GPU are in a different mode!)
        res = ep.verify_task_set_consistency(combined, ids, ids)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["expected_count"], 4)
        # Reversing order INSIDE 10W MUST still be rejected as E_TASK_ORDER
        bad_ids = ["t-15-cpk", "t-15-bart", "t-10-bart", "t-10-cpk"]
        with self.assertRaises(ep.PlanValidationError) as ctx:
            ep.verify_task_set_consistency(combined, bad_ids, bad_ids)
        self.assertEqual(ctx.exception.code, "E_TASK_ORDER")
        # Also verify the real repository doc/topic11/pilot-plan.json combined 15W+10W CSV if present
        pilot_json = PROJECT / "doc" / "topic11" / "pilot-plan.json"
        if pilot_json.is_file():
            real_pilot = ep.load_plan(pilot_json)
            all_tasks = ep.expand_tasks(real_pilot, "15W", profile="pilot", include_conditional=True) + \
                        ep.expand_tasks(real_pilot, "10W", profile="pilot", include_conditional=True)
            all_ids = [t["task_id"] for t in all_tasks]
            real_res = ep.verify_task_set_consistency(all_tasks, all_ids, all_ids)
            self.assertEqual(real_res["status"], "PASS")
            self.assertEqual(real_res["expected_count"], len(all_tasks))

    def test_manifest_validation_rejects_all_schema_and_semantic_defects(self):
        base = _sample_task("t-ok")
        bad_cases = {
            "duplicate_id": ([base, _sample_task("t-ok")], "E_PLAN_DUPLICATE_TASK_ID"),
            "wrong_mode": ([_sample_task("t-1", mode="10W")], "E_PLAN_MODE"),
            "invalid_config_id": ([_sample_task("t-1", config_id="ghost_model")], "E_PLAN_INVALID_CONFIG_ID"),
            "invalid_tier": ([_sample_task("t-1", tier="optional")], "E_PLAN_SCHEMA"),
            "invalid_basis": ([_sample_task("t-1", estimate_basis="guess")], "E_PLAN_SCHEMA"),
            "zero_est": ([_sample_task("t-1", estimated_seconds=0.0)], "E_PLAN_SCHEMA"),
            "max_lt_est": ([_sample_task("t-1", estimated_seconds=200.0, max_seconds=100.0)], "E_PLAN_BUDGET"),
            "run_in_pilot": ([_sample_task("t-1", profile="run")], "E_PLAN_PROFILE_MISMATCH"),
            "self_dep": ([_sample_task("t-1", dependencies=["t-1"])], "E_PLAN_DEPENDENCY_CYCLE"),
            "cycle_dep": ([_sample_task("t-1", dependencies=["t-2"]), _sample_task("t-2", dependencies=["t-1"])],
                          "E_PLAN_DEPENDENCY_CYCLE"),
            "bartlett_no_recheck": ([_sample_task("t-1", config_id="bartlett", backend="gpu_native",
                                                  post_exit_recheck=False)], "E_PLAN_BARTLETT_POST_EXIT"),
            "missing_required": ([{k: v for k, v in base.items() if k != "estimate_basis"}], "E_PLAN_MISSING_FIELD"),
            "unknown_field": ([{**base, "surprise": 1}], "E_PLAN_UNKNOWN_FIELD"),
        }
        for name, (tasks, code) in bad_cases.items():
            with self.subTest(name):
                with self.assertRaises(ep.PlanError) as ctx:
                    make_plan(kind="pilot", modes=("15W",), task_manifest=tasks)
                self.assertEqual(ctx.exception.code, code, ctx.exception.message)
        # Formal plan rejecting profile="pilot"
        with self.assertRaises(ep.PlanValidationError) as ctx:
            make_plan(kind="formal", modes=("15W",), task_manifest=[_sample_task("t-p", profile="pilot")])
        self.assertEqual(ctx.exception.code, "E_PLAN_PROFILE_MISMATCH")

    def test_verify_task_set_consistency_and_legacy_synthesis(self):
        legacy_plan = make_plan(kind="formal", modes=("15W",), selection={"config_ids": ["cpk_full", "bartlett"], "rounds": [1]})
        synth = ep.expand_tasks(legacy_plan, "15W")
        ids = [t["task_id"] for t in synth]
        ok = ep.verify_task_set_consistency(synth, ids, ids)
        self.assertEqual(ok["status"], "PASS")
        self.assertEqual(ok["expected_count"], len(synth))
        # Missing dispatched
        with self.assertRaises(ep.PlanValidationError) as ctx:
            ep.verify_task_set_consistency(synth, ids[:-1], ids)
        self.assertEqual(ctx.exception.code, "E_TASK_SET_MISMATCH")
        self.assertEqual(ctx.exception.detail["missing_dispatched"], [ids[-1]])
        # Extra accepted
        with self.assertRaises(ep.PlanValidationError) as ctx:
            ep.verify_task_set_consistency(synth, ids, ids + ["ghost-task"])
        self.assertEqual(ctx.exception.code, "E_TASK_SET_MISMATCH")
        self.assertEqual(ctx.exception.detail["extra_accepted"], ["ghost-task"])
        # Duplicate dispatched
        with self.assertRaises(ep.PlanValidationError) as ctx:
            ep.verify_task_set_consistency(synth, ids + [ids[0]], ids)
        self.assertEqual(ctx.exception.code, "E_TASK_DUPLICATE")
        self.assertEqual(ctx.exception.detail["duplicate_dispatched"], [ids[0]])
        # Metadata mismatch (wrong variant)
        bad_acc = [
            {
                "task_id": t["task_id"],
                "phase": t["phase"],
                "mode": t["mode"],
                "variant": "wrong_var" if i == 0 else t["variant"],
                "profile": t["profile"],
                "config_id": t["config_id"],
                "backend": t["backend"],
                "round": t["round"],
            }
            for i, t in enumerate(synth)
        ]
        with self.assertRaises(ep.PlanValidationError) as ctx:
            ep.verify_task_set_consistency(synth, ids, bad_acc)
        self.assertEqual(ctx.exception.code, "E_TASK_METADATA_MISMATCH")
        # Missing required metadata fields in accepted dict -> E_TASK_METADATA_MISSING
        incomplete_acc = [{"task_id": t["task_id"]} for t in synth]
        with self.assertRaises(ep.PlanValidationError) as ctx:
            ep.verify_task_set_consistency(synth, ids, incomplete_acc)
        self.assertEqual(ctx.exception.code, "E_TASK_METADATA_MISSING")
        # Bartlett GPU out-of-order dispatch
        tasks = [
            _sample_task("t-a", config_id="cpk_full", backend="cpu1"),
            _sample_task("t-b", config_id="bartlett", backend="gpu_native"),
        ]
        plan = make_plan(kind="pilot", modes=("15W",), task_manifest=tasks)
        exp = ep.expand_tasks(plan, "15W")
        with self.assertRaises(ep.PlanValidationError) as ctx:
            ep.verify_task_set_consistency(exp, ["t-b", "t-a"], ["t-b", "t-a"])
        self.assertEqual(ctx.exception.code, "E_TASK_ORDER")


class AssetFreezeAndQuarantineTests(TempCase):
    def test_asset_plan_csv_is_automatically_bound_in_freeze_and_numeric_layer(self):
        root = make_project(self.tmp / "p")
        asset_csv = write(root / "doc/topic11-asset-plan.csv",
                          "config_id,method,latency,power,trt,static_gpu,discrete\ncpk_full,CPK-Net,1,1,1,1,0\n")
        plan = make_plan(deps=DEPS)
        plan_path = write(self.tmp / "plan.json", json.dumps(plan))
        freeze = ep.build_freeze_manifest(
            project_root=root, plan=plan, plan_files={"plan": plan_path}, parameter_files={},
            input_signatures={"a": 1}, weights={"w": SHA}, references={"r": SHA}, engines={"e": SHA},
            environment={"device": {"d": 1}, "runtime": {"r": 1}}, preparation_validations=prep_validations(),
        )
        self.assertIn("asset_plan", freeze["plan_files"])
        self.assertEqual(freeze["plan_files"]["asset_plan"]["sha256"], ep.sha256_file(asset_csv))
        self.assertIn("doc/topic11-asset-plan.csv", freeze["code_digest_layers"]["layers"]["numeric"]["files"])
        # Mutating doc/topic11-asset-plan.csv MUST invalidate numeric layer AND compute_local_digests!
        write(asset_csv, "config_id,method,latency,power,trt,static_gpu,discrete\ncpk_full,CPK-Net,1,0,1,1,0\n")
        change = ep.classify_change(freeze["code_digest_layers"], ep.code_digest_layers(root))
        self.assertIn("numeric", change["changed_layers"])
        self.assertFalse(change["credentials_valid"])
        live = ep.compute_local_digests(project_root=root, plan=plan, plan_path=plan_path, freeze_manifest=freeze)
        self.assertNotEqual(live["assets"], freeze["digests"]["assets"])
        self.assertNotEqual(live["params"], freeze["digests"]["params"])

    def test_simulated_output_layout_quarantines_and_protects_production_trees(self):
        project = self.tmp / "proj"
        (project / "output/data").mkdir(parents=True)
        sim_layout = ep.OutputLayout(project, R2_ID, simulated=True)
        self.assertIn("_simulated", sim_layout.root.parts)
        for prod_sub in ("pilot", "verification", "run"):
            with self.assertRaises(ep.PathGuardError) as ctx:
                sim_layout.guard.check(sim_layout.prod_root / prod_sub / "x.json")
            self.assertEqual(ctx.exception.code, "E_PROTECTED")
        # Simulated RunRecord never upgrades SEALED.json to formal
        run_dir = sim_layout.run_dir("run-sim-0001", "15W")
        plan = make_plan(modes=("15W",))
        plan_path = write(self.tmp / "p.json", json.dumps(plan))
        root = make_project(self.tmp / "src")
        freeze = ep.build_freeze_manifest(
            project_root=root, plan=plan, plan_files={"plan": plan_path}, parameter_files={},
            input_signatures={"a": 1}, weights={"w": SHA}, references={"r": SHA}, engines={"e": SHA},
            environment={"device": {"d": 1}, "runtime": {"r": 1}}, preparation_validations=prep_validations(),
        )
        rec = ep.RunRecord(run_dir, guard=sim_layout.guard)
        manifest = rec.write_manifest(
            run_id="run-sim-0001", mode="15W", plan=plan, verification_id="verify-sim-1",
            binding=ep.build_binding(run_id="run-sim-0001", r2_id=R2_ID, plan=plan, freeze_manifest=freeze),
            expected_keys=[list(k) for k in ep.order_keys(plan, "15W")],
            execution_env="formal", simulated=True,
        )
        self.assertEqual(manifest["execution_env"], "simulation")
        self.assertTrue(manifest["simulated"])
        self.assertFalse(manifest["authorizes_real_device"])
        sealed = rec.seal(execution_env="formal", simulated=False)
        self.assertEqual(sealed["execution_env"], "simulation")
        self.assertTrue(sealed["simulated"])
        self.assertFalse(sealed["authorizes_real_device"])

    def test_append_jsonl_fsync_appends_multiple_lines(self):
        path = self.tmp / "interrupts.jsonl"
        ep.append_jsonl_fsync(path, {"seq": 1, "reason": "first"})
        ep.append_jsonl_fsync(path, {"seq": 2, "reason": "second"})
        lines = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([ln["seq"] for ln in lines], [1, 2])


class Stage2SecondRemediationPlanTests(TempCase):
    def test_atomic_publish_rejects_format_mismatch_and_cloned_outputs(self):
        # JSON dict written to .csv -> E_FORMAT_MISMATCH
        with self.assertRaises(ep.PublishError) as ctx:
            ep.atomic_publish(self.tmp / "bad_csv", {"per_window.csv": {"status": "PASS"}})
        self.assertEqual(ctx.exception.code, "E_FORMAT_MISMATCH")
        # Multi-line pretty JSON written to .jsonl -> E_FORMAT_MISMATCH
        with self.assertRaises(ep.PublishError) as ctx:
            ep.atomic_publish(self.tmp / "bad_jsonl", {"events.jsonl": {"status": "PASS", "a": 1}})
        self.assertEqual(ctx.exception.code, "E_FORMAT_MISMATCH")
        # Distinct output files carrying identical non-empty bytes -> E_CLONED_OUTPUTS
        same_json = {"task_id": "t1", "val": 123}
        with self.assertRaises(ep.PublishError) as ctx:
            ep.atomic_publish(self.tmp / "cloned", {"a.json": same_json, "b.json": same_json})
        self.assertEqual(ctx.exception.code, "E_CLONED_OUTPUTS")
        # Valid distinct CSV + JSONL + JSON succeed
        rec = ep.atomic_publish(
            self.tmp / "good_out",
            {
                "data.csv": "a,b\n1,2\n",
                "events.jsonl": '{"t":1,"phase":"start"}\n',
                "summary.json": {"ok": True, "n": 1},
            },
            marker="pilot_task",
        )
        self.assertEqual(set(rec["files"]), {"data.csv", "events.jsonl", "summary.json"})
        self.assertEqual(ep.verify_published(self.tmp / "good_out", "pilot_task"), [])

    def test_task_spec_rejects_path_traversal_and_unknown_dependencies(self):
        with self.assertRaises(ep.PlanError) as ctx:
            make_plan(kind="pilot", modes=("15W",), task_manifest=[_sample_task("t-esc", expected_outputs=["../escape.json"])])
        self.assertEqual(ctx.exception.code, "E_PLAN_SCHEMA")
        with self.assertRaises(ep.PlanValidationError) as ctx:
            make_plan(kind="pilot", modes=("15W",), task_manifest=[_sample_task("t-baddep", dependencies=["nonexistent_dep"])])
        self.assertEqual(ctx.exception.code, "E_PLAN_UNKNOWN_DEPENDENCY")

    def test_compute_local_digests_zero_silent_backfill_and_merge_verified_digests(self):
        root = make_project(self.tmp / "p")
        plan = make_plan(deps=DEPS)
        plan_path = write(self.tmp / "plan.json", json.dumps(plan))
        freeze = ep.build_freeze_manifest(
            project_root=root, plan=plan, plan_files={"plan": plan_path}, parameter_files={},
            input_signatures={"axes": "sig"}, weights={"w": SHA}, references={"r": SHA}, engines={"e": SHA},
            environment={"device": {"d": 1}, "runtime": {"r": 1}}, preparation_validations=prep_validations(),
        )
        local = ep.compute_local_digests(project_root=root, plan=plan, plan_path=plan_path, freeze_manifest=freeze)
        self.assertEqual(set(local.keys()), {"code", "plan", "params", "assets"})
        for board_cat in ("inputs", "weights", "references", "engine", "engines", "device", "runtime"):
            self.assertNotIn(board_cat, local)
        # merge_verified_digests rejects missing or None board categories
        with self.assertRaises(ep.CredentialError) as ctx:
            ep.merge_verified_digests(local, {})
        self.assertEqual(ctx.exception.code, "E_BOARD_DIGEST_MISSING")
        full_board = {k: freeze["digests"][k] for k in ("inputs", "weights", "references", "engines", "device", "runtime")}
        for omit in ("inputs", "weights", "references", "engines", "device", "runtime"):
            partial = {k: v for k, v in full_board.items() if k != omit}
            with self.subTest(omit=omit):
                with self.assertRaises(ep.CredentialError) as ctx:
                    ep.merge_verified_digests(local, partial)
                self.assertEqual(ctx.exception.code, "E_BOARD_DIGEST_MISSING")
        merged = ep.merge_verified_digests(local, full_board)
        for cat in ep.REQUIRED_DIGEST_CATEGORIES:
            self.assertIsNotNone(ep._get_digest_category(merged, cat))

    def test_stub_detector_rejects_dummy_note_keys_and_verify_credential_requires_all_v1_v7_refs(self):
        for payload in (
            {"status": "PASS"},
            {"status": "PASS", "note": "manually approved"},
            {"status": "PASS", "note": "ok", "message": "all good", "detail": {"ok": True, "comment": "fake"}},
            {"status": "PASS", "extra": True},
        ):
            p = write(self.tmp / f"stub_{abs(hash(json.dumps(payload, sort_keys=True)))}.json", json.dumps(payload))
            self.assertTrue(ep._is_bare_pass_stub(p), payload)
        real_p = write(self.tmp / "real_v6.json", json.dumps({"step": "V6", "drills": {"disconnect": {"rejected": True}}}))
        self.assertFalse(ep._is_bare_pass_stub(real_p))

        # Credential covering only V1..V6 (missing V7 raw evidence) MUST fail closed
        root = make_project(self.tmp / "p2")
        plan = make_plan(deps=DEPS)
        plan_path = write(self.tmp / "plan2.json", json.dumps(plan))
        freeze = ep.build_freeze_manifest(
            project_root=root, plan=plan, plan_files={"plan": plan_path}, parameter_files={},
            input_signatures={"axes": "sig"}, weights={"w": SHA}, references={"r": SHA}, engines={"e": SHA},
            environment={"device": {"d": 1}, "runtime": {"r": 1}}, preparation_validations=prep_validations(),
        )
        freeze_sha = ep.sha256_bytes(ep._pretty_bytes(freeze))
        vdir = self.tmp / "vdir_partial"
        checks = {}
        refs = []
        for s in ep.VERIFICATION_STEPS:
            sp = write(vdir / "steps" / f"{s}.json", json.dumps({"step": s, "detail": {"n": 1}}))
            checks[s] = {"status": "PASS", "evidence": [{"path": f"steps/{s}.json", "sha256": ep.sha256_file(sp)}]}
            if s != "V7":
                rp = write(vdir / "raw" / f"{s}_raw.json", json.dumps({"step": s, "samples": 100}))
                refs.append({"relpath": f"raw/{s}_raw.json", "size_bytes": rp.stat().st_size, "sha256": ep.sha256_file(rp), "step": s, "raw_artifact": True})
        deps = [
            {"dep_id": "dep-frontend", "method": "recheck_r1", "status": "PASS", "evidence": checks["V4"]["evidence"]},
            {"dep_id": "dep-extra", "method": "not_applicable", "status": "PASS", "evidence": checks["V4"]["evidence"]},
        ]
        cred = ep.build_credential(
            profile="full", plan=plan, mode="15W", verification_id="verify-partial",
            freeze_manifest=freeze, freeze_manifest_sha256=freeze_sha, digests=freeze["digests"],
            dependencies=deps, checks=checks, scope_status="PASS", evidence_refs=refs,
        )
        with self.assertRaises(ep.CredentialError) as ctx:
            ep.verify_credential(cred, plan=plan, mode="15W", freeze_manifest=freeze, evidence_root=vdir)
        self.assertEqual(ctx.exception.code, "E_EVIDENCE")

    def test_three_end_verify_fails_closed_on_empty_or_malformed_manifests(self):
        rep_empty = ep.three_end_verify({}, {}, {})
        self.assertEqual(rep_empty["status"], "FAIL")
        self.assertTrue(any("E_EMPTY_MANIFEST" in e for e in rep_empty["errors"]))
        bad_sha = {"files": {"a.json": {"sha256": None, "size": 10}}}
        rep_sha = ep.three_end_verify(bad_sha, bad_sha, bad_sha)
        self.assertEqual(rep_sha["status"], "FAIL")
        self.assertTrue(any("E_INVALID_DIGEST" in e for e in rep_sha["errors"]))
        bad_sz = {"files": {"a.json": {"sha256": SHA, "size": None}}}
        rep_sz = ep.three_end_verify(bad_sz, bad_sz, bad_sz)
        self.assertEqual(rep_sz["status"], "FAIL")
        self.assertTrue(any("E_MISSING_SIZE" in e for e in rep_sz["errors"]))

    def test_seal_derives_status_and_verify_results_on_disk_detects_missing_or_tampered(self):
        root = make_project(self.tmp / "p3")
        plan = make_plan(modes=("15W",), selection={"config_ids": ["cpk_full"], "rounds": [1]})
        plan_path = write(self.tmp / "plan3.json", json.dumps(plan))
        freeze = ep.build_freeze_manifest(
            project_root=root, plan=plan, plan_files={"plan": plan_path}, parameter_files={},
            input_signatures={"axes": "sig"}, weights={"w": SHA}, references={"r": SHA}, engines={"e": SHA},
            environment={"device": {"d": 1}, "runtime": {"r": 1}}, preparation_validations=prep_validations(),
        )
        run_dir = self.tmp / "run" / "run-seal-1" / "15W"
        rec = ep.RunRecord(run_dir)
        expected = [list(k) for k in ep.order_keys(plan, "15W")]
        rec.write_manifest(
            run_id="run-seal-1", mode="15W", plan=plan, verification_id="verify-1",
            binding=ep.build_binding(run_id="run-seal-1", r2_id=R2_ID, plan=plan, freeze_manifest=freeze),
            expected_keys=expected, execution_env="formal", simulated=False,
        )
        seg = rec.begin_segment()
        k0 = expected[0]
        kname = ep.key_name(k0)
        res_obj = {"key": k0, "value": 1.25}
        fsha = ep.write_once_json(run_dir / "results" / f"{kname}.json", res_obj)
        rec.record_results_index(seg, {
            kname: {
                "key": k0, "valid": True, "status": "PASS",
                "result_relpath": f"results/{kname}.json",
                "result_sha256": fsha,
                "canonical_sha256": ep.canonical_sha256(res_obj),
            }
        })
        self.assertEqual(ep.verify_results_on_disk(run_dir), [])
        # Tamper file on disk -> detected
        (run_dir / "results" / f"{kname}.json").write_text('{"tampered": true}\n', encoding="utf-8")
        self.assertTrue(any("file_sha_mismatch" in p for p in ep.verify_results_on_disk(run_dir)))
        # Delete file on disk -> detected
        (run_dir / "results" / f"{kname}.json").unlink()
        self.assertTrue(any("missing_file" in p for p in ep.verify_results_on_disk(run_dir)))
        # Seal on FAIL verdict sets status="FAIL" and authorizes_real_device=False
        rec.record_scientific_verdict(seg, "FAIL")
        sealed_fail = rec.seal()
        self.assertEqual(sealed_fail["status"], "FAIL")
        self.assertFalse(sealed_fail["authorizes_real_device"])

        # Seal on PASS verdict (formal, non-simulated) sets status="PASS" and authorizes_real_device=True
        run_dir_ok = self.tmp / "run" / "run-seal-2" / "15W"
        rec_ok = ep.RunRecord(run_dir_ok)
        rec_ok.write_manifest(
            run_id="run-seal-2", mode="15W", plan=plan, verification_id="verify-1",
            binding=ep.build_binding(run_id="run-seal-2", r2_id=R2_ID, plan=plan, freeze_manifest=freeze),
            expected_keys=expected, execution_env="formal", simulated=False,
        )
        seg2 = rec_ok.begin_segment()
        rec_ok.record_scientific_verdict(seg2, "PASS")
        sealed_pass = rec_ok.seal()
        self.assertEqual(sealed_pass["status"], "PASS")
        self.assertTrue(sealed_pass["authorizes_real_device"])

    def test_expand_tasks_and_export_csv_phase_filtering(self):
        tasks = [
            _sample_task("t-p0", phase="P0", order=0),
            _sample_task("t-p1", phase="P1", order=1),
            _sample_task("t-p2", phase="P2", order=2),
            _sample_task("t-p3", phase="P3", order=3, tier="conditional"),
        ]
        plan = make_plan(kind="pilot", modes=("15W",), task_manifest=tasks)
        only_p0 = ep.expand_tasks(plan, "15W", profile="pilot", phases=["P0"])
        self.assertEqual([t["task_id"] for t in only_p0], ["t-p0"])
        p0_p1 = ep.expand_tasks(plan, "15W", profile="pilot", phases=["P0", "P1"])
        self.assertEqual([t["task_id"] for t in p0_p1], ["t-p0", "t-p1"])
        csv_path = self.tmp / "p0_expected.csv"
        exported = ep.export_expected_csv(plan, "15W", csv_path, profile="pilot", phases=["P0"])
        self.assertEqual([t["task_id"] for t in exported], ["t-p0"])
        with self.assertRaises(ep.PlanValidationError) as ctx:
            ep.expand_tasks(plan, "15W", profile="pilot", phases=["P9"])
        self.assertEqual(ctx.exception.code, "E_PLAN_PHASE")
        # Legal skip records count as accepted without failing consistency
        full_rec = {k: only_p0[0][k] for k in ("task_id", "phase", "mode", "variant", "profile", "config_id", "backend", "round")}
        res_skip = ep.verify_task_set_consistency(only_p0, [full_rec], [], legal_skipped_records=[full_rec])
        self.assertEqual(res_skip["status"], "PASS")
        self.assertEqual(res_skip["legal_skipped_count"], 1)


class StaticContractTests(unittest.TestCase):
    def test_edge_plan_is_standard_library_only_and_does_not_import_edge_benchmark(self):
        stdlib = set(sys.stdlib_module_names)
        allowed_internal = {
            "scripts.remote_workflow",
            "scripts.remote_workflow.edge_artifacts",
            "scripts.remote_workflow.edge_plan",
        }
        for rel in ("edge_plan.py", "edge_artifacts.py", "edge_haiqin_verifier.py"):
            path = PROJECT / "scripts/remote_workflow" / rel
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                for name in names:
                    self.assertTrue(
                        name.split(".")[0] in stdlib or name in allowed_internal,
                        f"{rel}: non-stdlib/disallowed import {name}",
                    )
                    self.assertNotIn("edge_benchmark", name)
            self.assertNotIn("edge_benchmark import", text)
            for forbidden in ("hashlib.file_digest(", "import tomllib"):
                self.assertNotIn(forbidden, text)

    def test_python310_syntax(self):
        for name in ("edge_plan.py", "edge_dispatch.py", "edge_artifacts.py", "edge_haiqin_verifier.py"):
            ast.parse((PROJECT / "scripts/remote_workflow" / name).read_text(encoding="utf-8"), feature_version=(3, 10))


if __name__ == "__main__":
    unittest.main()
