"""Unit tests for Topic 09 field baselines frozen TOML presets (60 files / 204 slots)."""
from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest import mock

from scripts.data_processing.generation_config import CORE_GENERATION_SOURCE_PATHS, ROOT
from scripts.network_training.catalog import SCM_ONLY_MODELS, resolve_selection
from scripts.remote_workflow import config, worker

PRESETS_DIR = ROOT / "scripts/remote_workflow/presets"
TOPIC09_DIR = PRESETS_DIR / "academic_baselines/topic09_field_baselines"
REVIEW_PROTOCOLS_DIR = PRESETS_DIR / "academic_baselines/review_20261109/protocols"
TOPIC06_Q1_BS16 = PRESETS_DIR / "small_sample_generalization/topic06_bridge_sota/main_bs16/q1_f100_s2026.toml"

TOPIC0708_LIVE_SCM_KEYS = {
    "q1": "f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879",
    "q2": "22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2",
    "q3": "7d0756ce09ef89f5eec4ba3f57f400949cced41a975f9317bb4435aa8e61a11b",
    "q4": "2ba63a9ae9b01a191beef0826dc725e77189ab4e33a6f02f02b6e934e8c85877",
}

EXPECTED_TOPIC09_CACHE_KEYS = {
    ("q1", "SCM"): "1b5ce94c8440694b5a46fff55ee00f14eef504541657defbe7290c2c95326274",
    ("q2", "SCM"): "45953aa538564c6ffc420e9f8987d1547eb102c7af147e6b92f4759c81a08387",
    ("q3", "SCM"): "db53089a6756cb599325648aeeee845bd8fdc6f78a754bde7456d0b02d3b85fd",
    ("q4", "SCM"): "5bce8eb4a954beeafd9454c189c9bc8b954f711830e8ab9d9d634a3a54e53439",
    ("q5", "RBD"): "58e8e1c3be535307fd7b3f2d9edf90a81d91f61362c5ce139839536ca0dcafbb",
}

FRAC_TO_STRIDE = {
    "f100": 1,
    "f050": 2,
    "f025": 4,
    "f012": 8,
}
SEEDS = (2026, 2027, 2028)
SCM_QUADRANTS = ("q1", "q2", "q3", "q4")
EXPECTED_TASK91_NETWORKS = ["NiuFNN", "ACA_Paper", "LD_Paper", "MTCL_Paper"]
EXPECTED_VAL_GAP_S = {"q1": 1.0, "q2": 1.0, "q3": 9.0, "q4": 9.0, "q5": 1.0}
REVIEW_TEMPLATE_NAMES = {
    "q1": "q1_s1_before_s2026.toml",
    "q2": "q2_s1_after_s2026.toml",
    "q3": "q3_mel64_w9_before_s2026.toml",
    "q4": "q4_mel64_w9_after_s2026.toml",
}
MODEL_SWITCH_PREFIXES = ("proto_", "cproto_", "bproto_", "conformer_", "mtcl_")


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


def _build_worker_fixture(run_dir: Path) -> tuple[worker.Worker, list[dict[str, object]], str]:
    raw_origindata = (ROOT / "Origindata").resolve()
    if not raw_origindata.is_dir():
        raise AssertionError(f"Origindata directory missing at {raw_origindata}")

    instance = worker.Worker(run_dir)
    instance.project.mkdir(parents=True, exist_ok=True)
    (instance.project / "Origindata").symlink_to(raw_origindata, target_is_directory=True)
    lock_hash = worker.file_hash(ROOT / "uv.lock")
    manifest_files = [
        {
            "path": rel,
            "size": (ROOT / rel).stat().st_size,
            "sha256": worker.file_hash(ROOT / rel),
        }
        for rel in CORE_GENERATION_SOURCE_PATHS
    ]
    return instance, manifest_files, lock_hash


class Topic09PresetsContractTests(unittest.TestCase):
    def test_inventory_counts_and_readme_keys(self) -> None:
        readme_path = TOPIC09_DIR / "README.md"
        self.assertTrue(readme_path.is_file(), "Missing topic09_field_baselines/README.md")
        readme_text = readme_path.read_text(encoding="utf-8")
        for key in EXPECTED_TOPIC09_CACHE_KEYS.values():
            self.assertIn(key, readme_text)
        for key in TOPIC0708_LIVE_SCM_KEYS.values():
            self.assertIn(key, readme_text)

        all_tomls = sorted(p for p in TOPIC09_DIR.rglob("*.toml") if not p.name.startswith("._"))
        self.assertEqual(len(all_tomls), 60)

        t91_tomls = sorted(
            p for p in (TOPIC09_DIR / "task91_scm_bs16").rglob("*.toml") if not p.name.startswith("._")
        )
        t92_tomls = sorted(
            p for p in (TOPIC09_DIR / "task92_rbd_q5_bs16").rglob("*.toml") if not p.name.startswith("._")
        )
        self.assertEqual(len(t91_tomls), 48)
        self.assertEqual(len(t92_tomls), 12)

        expected_rel_paths: set[Path] = set()
        for q in SCM_QUADRANTS:
            for frac in FRAC_TO_STRIDE:
                for seed in SEEDS:
                    expected_rel_paths.add(Path("task91_scm_bs16") / q / f"{q}_{frac}_s{seed}.toml")
        for frac in FRAC_TO_STRIDE:
            for seed in SEEDS:
                expected_rel_paths.add(Path("task92_rbd_q5_bs16") / f"q5_{frac}_s{seed}.toml")

        actual_rel_paths = {p.relative_to(TOPIC09_DIR) for p in all_tomls}
        self.assertEqual(actual_rel_paths, expected_rel_paths)

    def test_task91_scm_presets_schema_and_parity_with_review_protocols(self) -> None:
        total_slots = 0
        for q in SCM_QUADRANTS:
            review_cfg = tomllib.loads((REVIEW_PROTOCOLS_DIR / REVIEW_TEMPLATE_NAMES[q]).read_text(encoding="utf-8"))
            review_ds = copy.deepcopy(review_cfg["dataset"])
            review_ds["manual_dataset_variant_tag"] = ""
            review_ds["supplemental_features"] = ["aca"]

            for frac, expected_stride in FRAC_TO_STRIDE.items():
                for seed in SEEDS:
                    path = TOPIC09_DIR / "task91_scm_bs16" / q / f"{q}_{frac}_s{seed}.toml"
                    raw_cfg = tomllib.loads(path.read_text(encoding="utf-8"))
                    cfg = config.load_config(path)
                    plan = [resolve_selection(m, n) for m in cfg["experiment"]["methods"] for n in cfg["experiment"]["networks"]]
                    self.assertEqual(len(plan), 4)
                    total_slots += len(plan)

                    self.assertEqual(cfg["experiment"]["methods"], ["SCM"])
                    self.assertEqual(cfg["experiment"]["networks"], EXPECTED_TASK91_NETWORKS)
                    self.assertEqual(cfg["validation"]["seed"], seed)
                    self.assertEqual(cfg["validation"]["device"], "cuda")

                    self.assertEqual(raw_cfg["dataset"], review_ds)
                    self.assertEqual(raw_cfg["rbd"], review_cfg["rbd"])
                    self.assertEqual(raw_cfg["scm"], review_cfg["scm"])

                    tr = raw_cfg["training"]
                    self.assertEqual(tr["epochs"], 100)
                    self.assertEqual(tr["batch_size"], 16)
                    self.assertEqual(tr["predict_batch_size"], 64)
                    self.assertAlmostEqual(tr["lr"], 3e-4, places=12)
                    self.assertAlmostEqual(tr["weight_decay"], 1e-4, places=12)
                    self.assertAlmostEqual(tr["dropout"], 0.5, places=12)
                    self.assertEqual(tr["val_split_mode"], "periodic_blocked")
                    self.assertAlmostEqual(tr["val_fraction"], 0.20, places=12)
                    self.assertAlmostEqual(tr["val_gap_s"], EXPECTED_VAL_GAP_S[q], places=12)
                    if expected_stride == 1:
                        self.assertNotIn("train_subsample_stride", tr)
                    else:
                        self.assertEqual(tr.get("train_subsample_stride"), expected_stride)
                    for key in tr:
                        self.assertFalse(
                            key.startswith(MODEL_SWITCH_PREFIXES),
                            f"Unexpected model switch {key!r} in {path}",
                        )
        self.assertEqual(total_slots, 192)

    def test_task92_q5_rbd_presets_schema_and_no_scm_only_models(self) -> None:
        t06_cfg = tomllib.loads(TOPIC06_Q1_BS16.read_text(encoding="utf-8"))
        total_slots = 0
        for frac, expected_stride in FRAC_TO_STRIDE.items():
            for seed in SEEDS:
                path = TOPIC09_DIR / "task92_rbd_q5_bs16" / f"q5_{frac}_s{seed}.toml"
                raw_cfg = tomllib.loads(path.read_text(encoding="utf-8"))
                cfg = config.load_config(path)
                plan = [resolve_selection(m, n) for m in cfg["experiment"]["methods"] for n in cfg["experiment"]["networks"]]
                self.assertEqual(len(plan), 1)
                total_slots += len(plan)

                self.assertEqual(cfg["experiment"]["methods"], ["RBD"])
                self.assertEqual(cfg["experiment"]["networks"], ["NiuFNN"])
                for net in cfg["experiment"]["networks"]:
                    self.assertNotIn(net, SCM_ONLY_MODELS)
                self.assertEqual(cfg["validation"]["seed"], seed)
                self.assertEqual(cfg["validation"]["device"], "cuda")

                self.assertEqual(raw_cfg["dataset"], t06_cfg["dataset"])
                self.assertEqual(raw_cfg["dataset"]["manual_dataset_variant_tag"], "")
                self.assertNotIn("supplemental_features", raw_cfg["dataset"])
                self.assertEqual(raw_cfg["rbd"], t06_cfg["rbd"])
                self.assertEqual(raw_cfg["scm"], t06_cfg["scm"])

                tr = raw_cfg["training"]
                self.assertEqual(tr["epochs"], 100)
                self.assertEqual(tr["batch_size"], 16)
                self.assertEqual(tr["predict_batch_size"], 64)
                self.assertAlmostEqual(tr["lr"], 3e-4, places=12)
                self.assertAlmostEqual(tr["weight_decay"], 1e-4, places=12)
                self.assertAlmostEqual(tr["dropout"], 0.5, places=12)
                self.assertEqual(tr["val_split_mode"], "periodic_blocked")
                self.assertAlmostEqual(tr["val_fraction"], 0.20, places=12)
                self.assertAlmostEqual(tr["val_gap_s"], 1.0, places=12)
                if expected_stride == 1:
                    self.assertNotIn("train_subsample_stride", tr)
                else:
                    self.assertEqual(tr.get("train_subsample_stride"), expected_stride)
                for key in tr:
                    self.assertFalse(
                        key.startswith(MODEL_SWITCH_PREFIXES),
                        f"Unexpected model switch {key!r} in {path}",
                    )
        self.assertEqual(total_slots, 12)

    def test_cache_keys_disjoint_from_topic0708_scm_and_exact_q5_hit(self) -> None:
        versions = _pinned_numerical_versions_from_uv_lock()
        existing_live_scm_set = set(TOPIC0708_LIVE_SCM_KEYS.values())
        observed_task91_keys: dict[str, set[str]] = {q: set() for q in SCM_QUADRANTS}
        observed_q5_keys: set[str] = set()

        with tempfile.TemporaryDirectory(prefix="swellex-topic09-cache-") as tmp:
            run_dir = Path(tmp).resolve()
            instance, manifest_files, lock_hash = _build_worker_fixture(run_dir)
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
                mock.patch.object(
                    worker.importlib.metadata,
                    "version",
                    side_effect=lambda name: versions[name],
                ),
                mock.patch.object(worker, "file_hash", side_effect=caching_file_hash),
            ):
                for q in SCM_QUADRANTS:
                    for frac in FRAC_TO_STRIDE:
                        for seed in SEEDS:
                            path = TOPIC09_DIR / "task91_scm_bs16" / q / f"{q}_{frac}_s{seed}.toml"
                            cfg = config.load_config(path)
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
                            scm_key = ident["method_cache_keys"]["SCM"]
                            self.assertEqual(scm_key, EXPECTED_TOPIC09_CACHE_KEYS[(q, "SCM")])
                            self.assertNotIn(
                                scm_key,
                                existing_live_scm_set,
                                f"Task 9.1 {q} SCM aca cache key collides with Topic 07/08 live SCM key!",
                            )
                            observed_task91_keys[q].add(scm_key)

                for frac in FRAC_TO_STRIDE:
                    for seed in SEEDS:
                        path = TOPIC09_DIR / "task92_rbd_q5_bs16" / f"q5_{frac}_s{seed}.toml"
                        cfg = config.load_config(path)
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
                        self.assertEqual(list(ident["method_cache_keys"].keys()), ["RBD"])
                        rbd_key = ident["method_cache_keys"]["RBD"]
                        self.assertEqual(rbd_key, EXPECTED_TOPIC09_CACHE_KEYS[("q5", "RBD")])
                        observed_q5_keys.add(rbd_key)

        # Each SCM quadrant has exactly 1 shared cache key across all 4 densities x 3 seeds,
        # all 4 quadrants are pairwise distinct, and all 4 are disjoint from Topic 07/08 live SCM keys.
        unique_t91 = set()
        for q in SCM_QUADRANTS:
            self.assertEqual(len(observed_task91_keys[q]), 1)
            unique_t91.update(observed_task91_keys[q])
        self.assertEqual(len(unique_t91), 4)
        self.assertEqual(unique_t91 & existing_live_scm_set, set())
        self.assertEqual(observed_q5_keys, {EXPECTED_TOPIC09_CACHE_KEYS[("q5", "RBD")]})


if __name__ == "__main__":
    unittest.main()
