"""Unit tests for Topic 10 presets (24 CPK TOMLs, 3 Native-Q gate JSONs, 108 formal JSONs)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest import mock

from scripts.data_processing.generation_config import CORE_GENERATION_SOURCE_PATHS, ROOT
from scripts.network_training.catalog import resolve_selection
from scripts.remote_workflow import config, worker
from scripts.remote_workflow.paper_study import study_fit_policy, validate_plan
from scripts.remote_workflow.topic10_complete_sparse_presets import (
    ALIGNED_CPK_PROTOCOLS,
    COMPLETE_MODELS,
    FROZEN_LIVE_SCM_CACHE_KEYS,
    NATIVE_Q_PREPARED_DATA,
    NATIVE_Q_WARM_STARTS,
    PRESETS_ROOT,
    PROTOCOLS,
    SEEDS,
    SPARSE_STRIDES,
    STRIDE_TO_FRAC,
    TOPIC06_MAIN_BS16,
)


def _pinned_numerical_versions_from_uv_lock() -> dict[str, str]:
    lock_data = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    target = {"numpy", "scipy", "h5py"}
    versions: dict[str, str] = {}
    for pkg in lock_data.get("package", []):
        name = pkg.get("name")
        if name in target:
            versions[name] = str(pkg["version"])
    if set(versions) != target:
        raise AssertionError(f"uv.lock missing numerical packages: {sorted(target - set(versions))}")
    return versions


class Topic10PresetsTests(unittest.TestCase):
    def test_cpk_aligned_toml_inventory_schema_and_exact_cache_keys(self) -> None:
        toml_dir = PRESETS_ROOT / "cpk_aligned_toml"
        tomls = sorted(p for p in toml_dir.glob("*.toml") if not p.name.startswith("._"))
        self.assertEqual(len(tomls), 24)
        expected_names = {
            f"{q.lower()}_{STRIDE_TO_FRAC[s]}_s{seed}.toml"
            for q in ALIGNED_CPK_PROTOCOLS
            for s in (1, 2, 4, 8)
            for seed in SEEDS
        }
        self.assertEqual({p.name for p in tomls}, expected_names)

        versions = _pinned_numerical_versions_from_uv_lock()
        raw_origindata = (ROOT / "Origindata").resolve()
        self.assertTrue(raw_origindata.is_dir())
        lock_hash = worker.file_hash(ROOT / "uv.lock")
        manifest_files = [
            {"path": rel, "size": (ROOT / rel).stat().st_size, "sha256": worker.file_hash(ROOT / rel)}
            for rel in CORE_GENERATION_SOURCE_PATHS
        ]

        with tempfile.TemporaryDirectory(prefix="swellex-topic10-cache-") as tmp:
            run_dir = Path(tmp).resolve()
            instance = worker.Worker(run_dir)
            instance.project.mkdir(parents=True, exist_ok=True)
            (instance.project / "Origindata").symlink_to(raw_origindata, target_is_directory=True)
            instance.lock_hash = lock_hash
            instance.manifest = {"files": manifest_files}

            hash_cache: dict[Path, str] = {}
            real_file_hash = worker.file_hash

            def caching_file_hash(p: Path) -> str:
                resolved = p.resolve()
                digest = hash_cache.get(resolved)
                if digest is None:
                    digest = real_file_hash(resolved)
                    hash_cache[resolved] = digest
                return digest

            with (
                mock.patch.object(worker.importlib.metadata, "version", side_effect=lambda name: versions[name]),
                mock.patch.object(worker, "file_hash", side_effect=caching_file_hash),
            ):
                for q in ALIGNED_CPK_PROTOCOLS:
                    for stride in (1, 2, 4, 8):
                        frac = STRIDE_TO_FRAC[stride]
                        for seed in SEEDS:
                            name = f"{q.lower()}_{frac}_s{seed}.toml"
                            path = toml_dir / name
                            t06_raw = tomllib.loads((TOPIC06_MAIN_BS16 / name).read_text(encoding="utf-8"))
                            raw = tomllib.loads(path.read_text(encoding="utf-8"))
                            cfg = config.load_config(path)

                            self.assertEqual(cfg["experiment"]["methods"], ["SCM"])
                            self.assertEqual(cfg["experiment"]["networks"], ["complex_BridgeProtoNet"])
                            self.assertEqual(len([resolve_selection("SCM", "complex_BridgeProtoNet")]), 1)
                            self.assertEqual(cfg["validation"]["seed"], seed)
                            self.assertEqual(cfg["validation"]["device"], "cuda")

                            # Verbatim dataset/rbd/scm/grnn parity with Topic 06 Part A2
                            self.assertEqual(raw["dataset"], t06_raw["dataset"])
                            self.assertEqual(raw["rbd"], t06_raw["rbd"])
                            self.assertEqual(raw["scm"], t06_raw["scm"])
                            self.assertEqual(raw["grnn"], t06_raw["grnn"])

                            tr = raw["training"]
                            t06_tr = dict(t06_raw["training"])
                            t06_tr["val_gap_s"] = 2.0
                            self.assertEqual(tr, t06_tr)
                            if stride == 1:
                                self.assertNotIn("train_subsample_stride", tr)
                            else:
                                self.assertEqual(tr["train_subsample_stride"], stride)

                            cfg["remote"]["repository"] = str(ROOT.resolve())
                            cfg["remote"]["workspace"] = str(run_dir / "workspace")
                            instance.config = cfg
                            instance.request = {
                                "suite": "selected",
                                "selection": {
                                    "methods": cfg["experiment"]["methods"],
                                    "networks": cfg["experiment"]["networks"],
                                },
                            }
                            ident = instance.data_identity()
                            self.assertEqual(list(ident["method_cache_keys"].keys()), ["SCM"])
                            self.assertEqual(ident["method_cache_keys"]["SCM"], FROZEN_LIVE_SCM_CACHE_KEYS[q])

    def test_nativeq_gate_plans_contract(self) -> None:
        gate_dir = PRESETS_ROOT / "nativeq_gate_plans"
        files = sorted(p for p in gate_dir.glob("*.json") if not p.name.startswith("._"))
        self.assertEqual(len(files), 3)
        expected_names = {f"Q4-{model}-s8-gate.json" for model in COMPLETE_MODELS}
        self.assertEqual({p.name for p in files}, expected_names)
        for model in COMPLETE_MODELS:
            plan = json.loads((gate_dir / f"Q4-{model}-s8-gate.json").read_text(encoding="utf-8"))
            self.assertEqual(validate_plan(plan), plan)
            self.assertEqual(plan["profile"], "gate")
            self.assertIsNone(plan["gate"])
            self.assertEqual(plan["data"]["prepared"], NATIVE_Q_PREPARED_DATA)
            self.assertEqual(plan["data"]["warm_start"], NATIVE_Q_WARM_STARTS[model])
            self.assertEqual(
                plan["case"],
                {"protocol": "Q4", "model": model, "seed": 2026, "epochs": 1, "train_subsample_stride": 8},
            )

    def test_nativeq_formal_plans_inventory_and_gate_consistency(self) -> None:
        formal_dir = PRESETS_ROOT / "nativeq_formal_plans"
        self.assertTrue(formal_dir.is_dir(), "Missing nativeq_formal_plans directory")
        files = sorted(p for p in formal_dir.glob("*.json") if not p.name.startswith("._"))
        self.assertEqual(len(files), 108)
        expected_names = {
            f"{q}-{model}-s{stride}-seed{seed}.json"
            for q in PROTOCOLS
            for model in COMPLETE_MODELS
            for stride in SPARSE_STRIDES
            for seed in SEEDS
        }
        self.assertEqual({p.name for p in files}, expected_names)

        gate_plans = {
            model: json.loads((PRESETS_ROOT / "nativeq_gate_plans" / f"Q4-{model}-s8-gate.json").read_text(encoding="utf-8"))
            for model in COMPLETE_MODELS
        }
        seen_gates: dict[str, dict[str, str]] = {}
        for q in PROTOCOLS:
            for model in COMPLETE_MODELS:
                for stride in SPARSE_STRIDES:
                    for seed in SEEDS:
                        path = formal_dir / f"{q}-{model}-s{stride}-seed{seed}.json"
                        plan = json.loads(path.read_text(encoding="utf-8"))
                        self.assertEqual(validate_plan(plan), plan)
                        self.assertEqual(plan["profile"], "formal")
                        self.assertEqual(
                            plan["case"],
                            {"protocol": q, "model": model, "seed": seed, "epochs": 100, "train_subsample_stride": stride},
                        )
                        self.assertEqual(plan["data"], gate_plans[model]["data"])
                        self.assertEqual(study_fit_policy(plan), study_fit_policy(gate_plans[model]))
                        prev = seen_gates.setdefault(model, plan["gate"])
                        self.assertEqual(plan["gate"], prev)


if __name__ == "__main__":
    unittest.main()
