"""Unit tests for Topic 07 cache key tightening and Group 3 dataset allowlists."""
from __future__ import annotations

import ast
import importlib.util
import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from scripts.data_processing.generation_config import CORE_GENERATION_SOURCE_PATHS, ROOT
from scripts.remote_workflow import worker
from scripts.remote_workflow.config import generation_methods, generation_payload, validate_config
from scripts.remote_workflow.paper_study_niu import _scoped_preparation
from scripts.remote_workflow.paper_study_transfer import LdStudyWorker
from scripts.remote_workflow.tests.test_remote import valid_config


EXPECTED_CORE_PATHS = (
    "scripts/data_processing/aca_author_features.py",
    "scripts/data_processing/aca_features.py",
    "scripts/data_processing/feature_math.py",
    "scripts/data_processing/generate.py",
    "scripts/data_processing/generation_config.py",
    "scripts/data_processing/generation_core.py",
    "scripts/data_processing/input_contract.py",
    "scripts/data_processing/pressure_features.py",
)

NON_CORE_PATHS = (
    "scripts/remote_workflow/validation/quick.py",
    "scripts/remote_workflow/validation/review_parity.py",
    "scripts/remote_workflow/validation/validate.py",
    "scripts/data_processing/aca_author_contract.py",
    "scripts/data_processing/dataset_validation.py",
    "scripts/data_processing/fixtures.py",
    "scripts/data_processing/numerical_validation.py",
    "scripts/data_processing/reporting.py",
    "scripts/network_training/common/h5_utils.py",
    "scripts/data_processing/kraken.py",
    "scripts/data_processing/simulation_bank.py",
    "scripts/data_processing/niu2019_source.py",
    "scripts/data_processing/niu2019_measured.py",
    "scripts/data_processing/ld2022_study.py",
    "scripts/data_processing/aca2025_study.py",
    "scripts/data_processing/mtcl2026_study.py",
    "scripts/data_processing/native_q_ld_source.py",
    "scripts/data_processing/native_q_prepare.py",
)


def _local_import_closure(entry_rel: str) -> tuple[str, ...]:
    """Compute sorted transitive `scripts.*` module closure via AST."""

    def resolve_module(module_name: str, out: set[str]) -> bool:
        mod_rel = module_name.replace(".", "/") + ".py"
        if (ROOT / mod_rel).is_file():
            out.add(mod_rel)
            return True
        return False

    visited: set[str] = set()
    queue = [entry_rel]
    while queue:
        rel = queue.pop(0)
        if rel in visited:
            continue
        visited.add(rel)
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        deps: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("scripts."):
                        resolve_module(alias.name, deps)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    raise AssertionError(f"Relative import not expected in {rel}")
                if node.module and node.module.startswith("scripts."):
                    resolve_module(node.module, deps)
                    for alias in node.names:
                        if alias.name != "*":
                            resolve_module(f"{node.module}.{alias.name}", deps)
        for dep in sorted(deps):
            if dep not in visited:
                queue.append(dep)
    return tuple(sorted(visited))


class Topic07CacheAndAllowlistTests(unittest.TestCase):
    def test_core_generation_allowlist_matches_spec_and_exists(self):
        self.assertEqual(CORE_GENERATION_SOURCE_PATHS, EXPECTED_CORE_PATHS)
        for rel in CORE_GENERATION_SOURCE_PATHS:
            self.assertTrue((ROOT / rel).is_file(), f"Missing core generation file: {rel}")

    def test_core_generation_allowlist_matches_generate_ast_closure(self):
        closure = _local_import_closure("scripts/data_processing/generate.py")
        self.assertEqual(CORE_GENERATION_SOURCE_PATHS, closure)

    def test_worker_cache_identity_excludes_validator_and_study_sources(self):
        with tempfile.TemporaryDirectory(prefix="swellex-topic07-cache-") as directory:
            run = Path(directory).resolve()
            instance = worker.Worker(run)
            instance.config = valid_config()
            repository = run / "raw_repository"
            raw = repository / "Origindata"
            names = [
                "positions/positions_vla.txt",
                "events/range/RangeEventS5/SproulToVLA.S5.txt",
                "environments/ctds/i9605.prn",
                *(f"events/S5/vla_matfiles/S5_VLA_NO_{n:02d}.mat" for n in range(1, 22)),
            ]
            for name in names:
                path = raw / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if name == "positions/positions_vla.txt":
                    path.write_text("\n".join(f"{n} {10.0 * n}" for n in range(1, 22)) + "\n", encoding="utf-8")
                else:
                    path.write_bytes(b"topic07 cache fixture")
            instance.project.mkdir()
            (instance.project / "Origindata").symlink_to(raw, target_is_directory=True)
            instance.config["remote"]["repository"] = str(repository)
            instance.config["remote"]["workspace"] = str(run / "workspace")
            instance.lock_hash = "a" * 64
            manifest_files = [
                {"path": rel, "sha256": f"{idx:064x}"}
                for idx, rel in enumerate((*EXPECTED_CORE_PATHS, *NON_CORE_PATHS), start=1)
            ]
            instance.manifest = {"files": manifest_files}

            with mock.patch.object(worker.importlib.metadata, "version", return_value="pinned-fixture"):
                baseline = instance.data_identity()
                payload = json.loads((run / "data_identity.json").read_text(encoding="utf-8"))
                self.assertNotIn("validator_sources", payload)
                for m_identity in payload["method_identities"].values():
                    self.assertNotIn("validator_sources", m_identity)
                self.assertEqual([item["path"] for item in payload["generator_sources"]], list(EXPECTED_CORE_PATHS))

                non_core_start = len(EXPECTED_CORE_PATHS)
                for idx in range(non_core_start, len(manifest_files)):
                    instance.manifest["files"][idx]["sha256"] = "f" * 64
                    updated = instance.data_identity()
                    self.assertEqual(updated["cache_key"], baseline["cache_key"])
                    self.assertEqual(updated["method_cache_keys"], baseline["method_cache_keys"])

                for idx in range(non_core_start):
                    prev = instance.data_identity()
                    instance.manifest["files"][idx]["sha256"] = f"{900 + idx:064x}"
                    changed = instance.data_identity()
                    self.assertNotEqual(changed["cache_key"], prev["cache_key"])
                    self.assertNotEqual(changed["method_cache_keys"], prev["method_cache_keys"])

    def test_paper_study_runtime_and_niu_allow_datasets_paper_studies(self):
        with tempfile.TemporaryDirectory(prefix="swellex-topic07-allow-") as directory:
            workspace = Path(directory).resolve()
            repository = workspace / "repo"
            repository.mkdir(parents=True)
            allowed_file = workspace / "datasets/paper_studies/ld2022/v1/source/bank.h5"
            allowed_file.parent.mkdir(parents=True)
            allowed_file.write_bytes(b"h5")
            outside_file = workspace / "datasets/SCM/arbitrary/bank.h5"
            outside_file.parent.mkdir(parents=True)
            outside_file.write_bytes(b"h5")

            run = workspace / "runs/20261117T000000Z-base-full-SCM-LD_Paper-01234567"
            run.mkdir(parents=True)
            study_worker = LdStudyWorker(run)
            study_worker.config = {"remote": {"repository": str(repository), "workspace": str(workspace)}}
            study_worker.plan = {"data": {"inputs": [{"path": str(allowed_file), "sha256": "0" * 64}]}}
            self.assertEqual(study_worker.input_identities(), {str(allowed_file): "0" * 64})

            study_worker.plan = {"data": {"inputs": [{"path": str(outside_file), "sha256": "0" * 64}]}}
            with self.assertRaisesRegex(ValueError, "Unpinned, changed or unsafe"):
                study_worker.input_identities()

            niu_ok = workspace / "datasets/paper_studies/niu2019/v2/source/source.h5"
            niu_bad = workspace / "datasets/paper_studies/ld2022/v1/source/bank.h5"
            self.assertTrue(_scoped_preparation(niu_ok, workspace))
            self.assertFalse(_scoped_preparation(niu_bad, workspace))
            self.assertFalse(_scoped_preparation(outside_file, workspace))

    @unittest.skipUnless(
        importlib.util.find_spec("h5py") is not None and importlib.util.find_spec("numpy") is not None,
        "requires h5py and numpy",
    )
    def test_generation_core_source_manifest_matches_allowlist(self):
        from scripts.data_processing.generation_core import source_manifest

        entries = source_manifest()
        self.assertEqual([item["path"] for item in entries], list(sorted(EXPECTED_CORE_PATHS)))
        for item in entries:
            self.assertEqual(len(item["sha256"]), 64)

    def test_topic07_full_matrix_presets_and_disjoint_dataset_keys(self):
        t7_dir = ROOT / "scripts/remote_workflow/presets/small_sample_generalization/topic07_full_matrix"
        t6_dir = ROOT / "scripts/remote_workflow/presets/small_sample_generalization/topic06_bridge_sota/main_bs16"
        t7_tomls = sorted(t7_dir.rglob("*.toml"))
        self.assertEqual(len(t7_tomls), 108)

        def dataset_signature(cfg, method):
            payload = generation_payload(cfg, methods=[method])
            if method == "RBD":
                return (method, json.dumps(payload["dataset"], sort_keys=True), json.dumps(payload["rbd"], sort_keys=True))
            ds = {k: v for k, v in payload["dataset"].items() if k != "ctd_file"}
            return (method, json.dumps(ds, sort_keys=True), json.dumps(payload["scm"], sort_keys=True))

        t7_keys = set()
        t7_slots = 0
        for path in t7_tomls:
            cfg = tomllib.loads(path.read_text(encoding="utf-8"))
            validate_config(cfg)
            self.assertEqual(cfg["experiment"]["networks"], ["complex_BridgeProtoNet"])
            self.assertEqual(cfg["training"]["batch_size"], 16)
            plan = [{"method": m} for m in cfg["experiment"]["methods"]]
            for method in generation_methods(cfg, plan):
                t7_slots += 1
                t7_keys.add(dataset_signature(cfg, method))
        self.assertEqual(t7_slots, 132)
        self.assertEqual(len(t7_keys), 11)

        t6_keys = set()
        for path in sorted(t6_dir.glob("*.toml")):
            cfg = tomllib.loads(path.read_text(encoding="utf-8"))
            plan = [{"method": m} for m in cfg["experiment"]["methods"]]
            for method in generation_methods(cfg, plan):
                t6_keys.add(dataset_signature(cfg, method))
        self.assertEqual(len(t6_keys), 5)
        self.assertEqual(t7_keys & t6_keys, set())


if __name__ == "__main__":
    unittest.main()
