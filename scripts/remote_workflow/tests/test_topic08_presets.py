"""Unit tests for Topic 08 JASA supplement frozen TOML presets (216 files / 270 slots)."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest import mock

from scripts.data_processing.generation_config import CORE_GENERATION_SOURCE_PATHS, ROOT
from scripts.remote_workflow import config, worker

PRESETS_DIR = ROOT / "scripts/remote_workflow/presets"
TOPIC08_DIR = PRESETS_DIR / "small_sample_generalization/topic08_jasa_supplement"
TOPIC06_MAIN_BS16_DIR = PRESETS_DIR / "small_sample_generalization/topic06_bridge_sota/main_bs16"
TOPIC05_MAIN_DIR = PRESETS_DIR / "small_sample_generalization/topic05_waveguide_proto/main_matrix"

EXPECTED_Q_KEYS = {
    ("q1", "SCM"): "f698683363a60709e8b35f632cc4cafa912df9ddb7376acd3b622fb1492c5879",  # Q1
    ("q2", "SCM"): "22e7e86fb5f7ae88ac24d9bf61b25c3c3f5c423eeca5951be768bca1959a2ee2",  # Q2
    ("q3", "SCM"): "7d0756ce09ef89f5eec4ba3f57f400949cced41a975f9317bb4435aa8e61a11b",  # Q3
    ("q4", "SCM"): "2ba63a9ae9b01a191beef0826dc725e77189ab4e33a6f02f02b6e934e8c85877",  # Q4
    ("q1", "RBD"): "58e8e1c3be535307fd7b3f2d9edf90a81d91f61362c5ce139839536ca0dcafbb",  # Q5
}

FRAC_TO_STRIDE = {
    "f100": 1,
    "f050": 2,
    "f025": 4,
    "f012": 8,
}
SEEDS = ("s2026", "s2027", "s2028")
QUADRANTS = ("q1", "q2", "q3", "q4")

T05_QUADRANT_PREFIX = {
    "q1": "q1_s1_before",
    "q2": "q2_s1_after",
    "q3": "q3_mel64_w9_before",
    "q4": "q4_mel64_w9_after",
}
T05_FRAC_SUFFIX = {
    "f100": "",
    "f050": "_sub50",
    "f025": "_sub25",
    "f012": "_sub12p5",
}

ALL_MODEL_SWITCH_KEYS = (
    "mtcl_lambda_cl",
    "conformer_striation_branch",
    "conformer_contrast_calibration",
    "conformer_hybrid_readout",
    "proto_bc_backbone",
    "proto_filter_mix",
    "proto_rnc_loss",
    "proto_local_residual",
    "cproto_striation_branch",
    "cproto_contrast_calibration",
    "cproto_memory_rnc",
    "cproto_multiscale_tangent",
    "bproto_radial_clean",
    "bproto_striation_product",
    "bproto_hybrid_ld_readout",
    "bproto_batch_renorm",
)


@dataclass(frozen=True)
class _LeafSpec:
    rel_dir: str
    group_tag: str
    network: str
    batch_size: int
    fracs: tuple[str, ...]
    expected_flags: dict[str, bool]

    @property
    def expected_toml_count(self) -> int:
        return len(QUADRANTS) * len(self.fracs) * len(SEEDS)

    @property
    def expected_slot_count(self) -> int:
        return 5 * len(self.fracs) * len(SEEDS)


LEAF_SPECS = (
    _LeafSpec(
        rel_dir="task81_renorm_25pct_bs64",
        group_tag="task81",
        network="complex_BridgeProtoNet",
        batch_size=64,
        fracs=("f025",),
        expected_flags={
            "bproto_radial_clean": True,
            "bproto_striation_product": True,
            "bproto_hybrid_ld_readout": True,
            "bproto_batch_renorm": False,
        },
    ),
    _LeafSpec(
        rel_dir="task82_bs16_dense_baselines/core/complex_freq_conformer_ld",
        group_tag="task82_core",
        network="complex_FreqConformer_LD",
        batch_size=16,
        fracs=("f100", "f050"),
        expected_flags={},
    ),
    _LeafSpec(
        rel_dir="task82_bs16_dense_baselines/core/bridge_a",
        group_tag="task82_core",
        network="audio_ProtoKernelNet",
        batch_size=16,
        fracs=("f100", "f050"),
        expected_flags={"proto_bc_backbone": False},
    ),
    _LeafSpec(
        rel_dir="task82_bs16_dense_baselines/ext/audio_proto_kernel_net",
        group_tag="task82_ext",
        network="audio_ProtoKernelNet",
        batch_size=16,
        fracs=("f100", "f050"),
        expected_flags={},
    ),
    _LeafSpec(
        rel_dir="task82_bs16_dense_baselines/ext/complex_conformer_proto_net",
        group_tag="task82_ext",
        network="complex_ConformerProtoNet",
        batch_size=16,
        fracs=("f100", "f050"),
        expected_flags={},
    ),
    _LeafSpec(
        rel_dir="task82_bs16_dense_baselines/ext/complex_freq_resnet",
        group_tag="task82_ext",
        network="complex_FreqResNet",
        batch_size=16,
        fracs=("f100", "f050"),
        expected_flags={},
    ),
    _LeafSpec(
        rel_dir="task83_bs16_loo_symmetry/tier2a_wo_radial_clean",
        group_tag="task83_tier2a",
        network="complex_BridgeProtoNet",
        batch_size=16,
        fracs=("f100", "f012"),
        expected_flags={
            "bproto_radial_clean": False,
            "bproto_striation_product": True,
            "bproto_hybrid_ld_readout": True,
            "bproto_batch_renorm": True,
        },
    ),
    _LeafSpec(
        rel_dir="task83_bs16_loo_symmetry/tier2b_remaining_loo/wo_striation_product",
        group_tag="task83_tier2b",
        network="complex_BridgeProtoNet",
        batch_size=16,
        fracs=("f100", "f012"),
        expected_flags={
            "bproto_radial_clean": True,
            "bproto_striation_product": False,
            "bproto_hybrid_ld_readout": True,
            "bproto_batch_renorm": True,
        },
    ),
    _LeafSpec(
        rel_dir="task83_bs16_loo_symmetry/tier2b_remaining_loo/wo_hybrid_ld",
        group_tag="task83_tier2b",
        network="complex_BridgeProtoNet",
        batch_size=16,
        fracs=("f100", "f012"),
        expected_flags={
            "bproto_radial_clean": True,
            "bproto_striation_product": True,
            "bproto_hybrid_ld_readout": False,
            "bproto_batch_renorm": True,
        },
    ),
    _LeafSpec(
        rel_dir="task83_bs16_loo_symmetry/tier2b_remaining_loo/wo_batch_renorm",
        group_tag="task83_tier2b",
        network="complex_BridgeProtoNet",
        batch_size=16,
        fracs=("f100",),
        expected_flags={
            "bproto_radial_clean": True,
            "bproto_striation_product": True,
            "bproto_hybrid_ld_readout": True,
            "bproto_batch_renorm": False,
        },
    ),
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


class Topic08PresetsContractTests(unittest.TestCase):
    def test_directory_inventory_counts_and_readme(self) -> None:
        readme_path = TOPIC08_DIR / "README.md"
        self.assertTrue(readme_path.is_file(), "Missing topic08_jasa_supplement/README.md")
        readme_text = readme_path.read_text(encoding="utf-8")
        for key in EXPECTED_Q_KEYS.values():
            self.assertIn(key, readme_text)

        all_tomls = sorted(p for p in TOPIC08_DIR.rglob("*.toml") if not p.name.startswith("._"))
        self.assertEqual(len(all_tomls), 216)

        group_tomls: dict[str, int] = {}
        group_slots: dict[str, int] = {}
        seen_paths: set[Path] = set()
        total_slots = 0

        for spec in LEAF_SPECS:
            leaf_dir = TOPIC08_DIR / spec.rel_dir
            self.assertTrue(leaf_dir.is_dir(), f"Missing leaf directory: {leaf_dir}")
            leaf_tomls = sorted(p for p in leaf_dir.glob("*.toml") if not p.name.startswith("._"))
            self.assertEqual(len(leaf_tomls), spec.expected_toml_count, spec.rel_dir)

            expected_names = sorted(
                f"{q}_{f}_{s}.toml" for q in QUADRANTS for f in spec.fracs for s in SEEDS
            )
            self.assertEqual([p.name for p in leaf_tomls], expected_names, spec.rel_dir)

            leaf_slots = sum(2 if p.name.startswith("q1_") else 1 for p in leaf_tomls)
            self.assertEqual(leaf_slots, spec.expected_slot_count, spec.rel_dir)

            seen_paths.update(leaf_tomls)
            total_slots += leaf_slots
            group_tomls[spec.group_tag] = group_tomls.get(spec.group_tag, 0) + len(leaf_tomls)
            group_slots[spec.group_tag] = group_slots.get(spec.group_tag, 0) + leaf_slots

        self.assertEqual(seen_paths, set(all_tomls))
        self.assertEqual(total_slots, 270)
        self.assertEqual(
            group_tomls,
            {
                "task81": 12,
                "task82_core": 48,
                "task82_ext": 72,
                "task83_tier2a": 24,
                "task83_tier2b": 60,
            },
        )
        self.assertEqual(
            group_slots,
            {
                "task81": 15,
                "task82_core": 60,
                "task82_ext": 90,
                "task83_tier2a": 30,
                "task83_tier2b": 75,
            },
        )

    def test_all_216_presets_load_validate_and_match_topic06_data_tables(self) -> None:
        total_slots = 0
        for spec in LEAF_SPECS:
            leaf_dir = TOPIC08_DIR / spec.rel_dir
            for path in sorted(p for p in leaf_dir.glob("*.toml") if not p.name.startswith("._")):
                q_tag, f_tag, s_tag = path.stem.split("_")
                expected_seed = int(s_tag[1:])
                expected_stride = FRAC_TO_STRIDE[f_tag]
                expected_methods = ["RBD", "SCM"] if q_tag == "q1" else ["SCM"]
                expected_val_gap = 1.0 if q_tag in {"q1", "q2"} else 9.0

                t06_ref_path = TOPIC06_MAIN_BS16_DIR / f"{q_tag}_f100_{s_tag}.toml"
                t05_ref_path = (
                    TOPIC05_MAIN_DIR
                    / f"{T05_QUADRANT_PREFIX[q_tag]}{T05_FRAC_SUFFIX[f_tag]}_{s_tag}.toml"
                )
                self.assertTrue(t06_ref_path.is_file(), f"Missing Topic 06 reference: {t06_ref_path}")
                self.assertTrue(t05_ref_path.is_file(), f"Missing Topic 05 reference: {t05_ref_path}")

                rel = path.relative_to(TOPIC08_DIR).as_posix()
                with self.subTest(preset=rel):
                    raw_toml = tomllib.loads(path.read_text(encoding="utf-8"))
                    cfg = config.load_config(path)
                    t06_cfg = config.load_config(t06_ref_path)
                    t05_cfg = config.load_config(t05_ref_path)

                    self.assertEqual(cfg["experiment"]["methods"], expected_methods)
                    self.assertEqual(cfg["experiment"]["networks"], [spec.network])
                    self.assertEqual(cfg["validation"]["seed"], expected_seed)
                    total_slots += len(expected_methods)

                    # Exact dataset / estimator config parity with Topic 06 Q1-Q5
                    self.assertEqual(cfg["dataset"], t06_cfg["dataset"])
                    self.assertEqual(cfg["rbd"], t06_cfg["rbd"])
                    self.assertEqual(cfg["scm"], t06_cfg["scm"])
                    self.assertEqual(cfg["remote"], t06_cfg["remote"])
                    self.assertEqual(cfg["validation"], t06_cfg["validation"])
                    self.assertEqual(cfg["dataset"]["manual_dataset_variant_tag"], "")
                    self.assertNotIn("supplemental_features", cfg["dataset"])

                    # Hyperparameters & splits
                    t = cfg["training"]
                    self.assertEqual(t["epochs"], 100)
                    self.assertEqual(t["batch_size"], spec.batch_size)
                    self.assertEqual(t["predict_batch_size"], 64)
                    self.assertEqual(t["lr"], 3e-4)
                    self.assertEqual(t["weight_decay"], 1e-4)
                    self.assertEqual(t["base_channels"], 16)
                    self.assertEqual(t["dropout"], 0.15)
                    self.assertEqual(t["loss_space"], "km")
                    self.assertEqual(t["huber_beta"], 0.5)
                    self.assertIs(t["normalize_input"], False)
                    self.assertEqual(t["val_split_mode"], "periodic_blocked")
                    self.assertEqual(t["val_fraction"], 0.20)
                    self.assertEqual(t["val_gap_s"], expected_val_gap)
                    self.assertEqual(t["num_workers"], 0)

                    # Stride parity (f100 omits stride keys, subsampled densities declare both)
                    self.assertEqual(config.train_subsample_stride(cfg), expected_stride)
                    self.assertEqual(config.grnn_reference_subsample_stride(cfg), expected_stride)
                    if expected_stride == 1:
                        self.assertNotIn("train_subsample_stride", raw_toml["training"])
                        self.assertNotIn("reference_subsample_stride", raw_toml["grnn"])
                    else:
                        self.assertEqual(raw_toml["training"]["train_subsample_stride"], expected_stride)
                        self.assertEqual(raw_toml["grnn"]["reference_subsample_stride"], expected_stride)

                    # Exact ablation flag discipline (no stray flags from other model families)
                    for flag_key in ALL_MODEL_SWITCH_KEYS:
                        if flag_key in spec.expected_flags:
                            self.assertIn(flag_key, raw_toml["training"])
                            self.assertIs(t[flag_key], spec.expected_flags[flag_key])
                        else:
                            self.assertNotIn(flag_key, raw_toml["training"])
                            self.assertNotIn(flag_key, t)

                    # Byte-level generation_payload parity across all method selections
                    for methods in (None, ("SCM",), ("RBD",), ("RBD", "SCM")):
                        t08_bytes = json.dumps(
                            config.generation_payload(cfg, methods=methods),
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                        t06_bytes = json.dumps(
                            config.generation_payload(t06_cfg, methods=methods),
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                        t05_bytes = json.dumps(
                            config.generation_payload(t05_cfg, methods=methods),
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                        self.assertEqual(t08_bytes, t06_bytes)
                        self.assertEqual(t08_bytes, t05_bytes)

        self.assertEqual(total_slots, 270)

    def test_all_216_presets_hit_exact_five_frozen_q1_q5_method_cache_keys(self) -> None:
        num_deps = _pinned_numerical_versions_from_uv_lock()
        with tempfile.TemporaryDirectory(prefix="swellex-topic08-cache-") as tmp:
            run_dir = Path(tmp).resolve()
            instance, manifest_files, lock_hash = _build_worker_fixture(run_dir)
            instance.lock_hash = lock_hash
            instance.manifest = {"files": manifest_files}

            # 1. Verify unmocked file_hash via Worker.data_identity() on q1..q4 representatives
            #    and verify q1 single-method dispatch split (--method SCM -> Q1, --method RBD -> Q5).
            hash_cache: dict[Path, str] = {}
            real_file_hash = worker.file_hash

            def caching_file_hash(path: Path) -> str:
                resolved = path.resolve()
                digest = hash_cache.get(resolved)
                if digest is None:
                    digest = real_file_hash(resolved)
                    hash_cache[resolved] = digest
                return digest

            with mock.patch.object(worker.importlib.metadata, "version", side_effect=lambda name: num_deps[name]):
                for q in QUADRANTS:
                    rep_path = TOPIC08_DIR / "task82_bs16_dense_baselines/core/complex_freq_conformer_ld" / f"{q}_f100_s2026.toml"
                    rep_cfg = config.load_config(rep_path)
                    rep_cfg["remote"]["repository"] = str(ROOT.resolve())
                    rep_cfg["remote"]["workspace"] = str(run_dir / "workspace")
                    instance.config = rep_cfg
                    instance.request = {
                        "suite": "selected",
                        "selection": {
                            "methods": rep_cfg["experiment"]["methods"],
                            "networks": rep_cfg["experiment"]["networks"],
                        },
                    }
                    ident = instance.data_identity()
                    expected_methods = ("RBD", "SCM") if q == "q1" else ("SCM",)
                    self.assertEqual(tuple(sorted(ident["method_cache_keys"])), tuple(sorted(expected_methods)))
                    for method in expected_methods:
                        self.assertEqual(ident["method_cache_keys"][method], EXPECTED_Q_KEYS[(q, method)])

                # Single-method split check on q1 (task81)
                q1_t81 = config.load_config(TOPIC08_DIR / "task81_renorm_25pct_bs64/q1_f025_s2026.toml")
                q1_t81["remote"]["repository"] = str(ROOT.resolve())
                q1_t81["remote"]["workspace"] = str(run_dir / "workspace")
                for split_method, expected_key in (
                    ("SCM", EXPECTED_Q_KEYS[("q1", "SCM")]),
                    ("RBD", EXPECTED_Q_KEYS[("q1", "RBD")]),
                ):
                    instance.config = copy.deepcopy(q1_t81)
                    instance.request = {
                        "suite": "selected",
                        "selection": {
                            "methods": [split_method],
                            "networks": q1_t81["experiment"]["networks"],
                        },
                    }
                    split_ident = instance.data_identity()
                    self.assertEqual(split_ident["method_cache_keys"], {split_method: expected_key})

                # 2. Verify all 216 TOMLs x methods (270 slots) through Worker.data_identity()
                checked_slots = 0
                with mock.patch.object(worker, "file_hash", side_effect=caching_file_hash):
                    for spec in LEAF_SPECS:
                        leaf_dir = TOPIC08_DIR / spec.rel_dir
                        for path in sorted(p for p in leaf_dir.glob("*.toml") if not p.name.startswith("._")):
                            q_tag = path.stem.split("_")[0]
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
                            expected_methods = ("RBD", "SCM") if q_tag == "q1" else ("SCM",)
                            self.assertEqual(
                                tuple(sorted(ident["method_cache_keys"])),
                                tuple(sorted(expected_methods)),
                            )
                            for method in expected_methods:
                                checked_slots += 1
                                self.assertEqual(
                                    ident["method_cache_keys"][method],
                                    EXPECTED_Q_KEYS[(q_tag, method)],
                                    f"Cache key mismatch on {path} ({method})",
                                )
                self.assertEqual(checked_slots, 270)


if __name__ == "__main__":
    unittest.main()
