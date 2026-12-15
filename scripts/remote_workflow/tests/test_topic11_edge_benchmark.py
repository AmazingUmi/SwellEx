"""Unit and negative-control tests for Topic 11 edge-benchmark pipeline.

Covers:
  - Pure-stdlib contracts (asset plan, 942 expected keys, NPY v1.0 <f4 reader/writer,
    protected output directories, sample CV, Python 3.10 AST compatibility)
  - Jetson runner read-only power-mode hard checks, single-writer lock, atomic
    markers, corrupt-digest recovery, cooldown timeout, deterministic plans
  - Topic 11 plotter stdlib isolation, Q3 historical MAE loading, cross-protocol
    rejection, proxy exclusion from empirical Pareto front, zero-watt suppression,
    and 300-DPI PNG verification
  - Streaming frontends (Q1/Q3 SCM, Q3 <= 1 ULP ring buffer + jump recovery,
    ACA-Author, LD-native, MTCL half-second slicing)
  - Static wrappers (CPK-Net, CPK-Base, FreqConformer, MTCL static Hermitian <= 1e-6,
    ACA dual-input matmul, LD/NiuFNN logits, GRNN/Bartlett split runners)
  - Bundle manifest negative controls (bad SHA, broken/escaping symlink, cross-protocol)

Does NOT depend on Jetson hardware or TensorRT runtime.
"""
from __future__ import annotations

import ast
import csv
import importlib.abc
import importlib.util
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[3]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.remote_workflow.edge_benchmark import (
    PROTECTED_OUTPUT_DIRS,
    assert_not_protected_output_dir,
    atomic_write_json,
    build_expected_keys,
    iter_npy_v1_f32_rows,
    load_asset_plan,
    read_npy_v1_f32_meta,
    sample_cv,
    sha256_file,
    write_npy_v1_f32,
    write_npy_v1_f32_bytes,
)
from scripts.remote_workflow.edge_benchmark.jetson_runner import (
    SingleWriterLock,
    build_mode_plan,
    marker_filename,
    run_cooldown,
    verify_marker_valid,
    verify_power_mode_contract,
)
from scripts.remote_workflow import topic11_jetson_edge_plots as t11_plots

_HAS_NUMPY = importlib.util.find_spec("numpy") is not None
_HAS_SCIPY = importlib.util.find_spec("scipy") is not None
_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None

ASSET_PLAN_CSV = PROJECT / "doc" / "topic11-asset-plan.csv"

SAMPLE_NVPMODEL_CONF = """\
< POWER_MODEL ID=1 NAME=10W >
CPU_ONLINE CORE_0 1
CPU_ONLINE CORE_1 1
CPU_ONLINE CORE_2 1
CPU_ONLINE CORE_3 1
TPC_POWER_GATING TPC_PG_MASK 252
CPU_A78_0 MAX_FREQ 1190400
GPU MAX_FREQ 612000000
EMC MAX_FREQ 2133000000

< POWER_MODEL ID=2 NAME=15W >
CPU_ONLINE CORE_0 1
CPU_ONLINE CORE_1 1
CPU_ONLINE CORE_2 1
CPU_ONLINE CORE_3 1
TPC_POWER_GATING TPC_PG_MASK 252
CPU_A78_0 MAX_FREQ 1420800
GPU MAX_FREQ 612000000
EMC MAX_FREQ -1
"""


def _build_mock_jetson_sysfs(
    root: Path,
    *,
    online: str = "0-3",
    cpu_max_khz: int = 1_420_800,
    gpu_max_hz: int = 612_000_000,
    conf_name: str = "nvpmodel_p3767_0000_super.conf",
    conf_text: str = SAMPLE_NVPMODEL_CONF,
    tj_mc: int = 45000,
) -> tuple[Path, Path, Path]:
    sysfs = root / "sys"
    (sysfs / "devices/system/cpu").mkdir(parents=True, exist_ok=True)
    (sysfs / "devices/system/cpu/online").write_text(f"{online}\n", encoding="utf-8")
    for c in range(4):
        d = sysfs / f"devices/system/cpu/cpu{c}/cpufreq"
        d.mkdir(parents=True, exist_ok=True)
        (d / "scaling_max_freq").write_text(f"{cpu_max_khz}\n", encoding="utf-8")
        (d / "scaling_governor").write_text("schedutil\n", encoding="utf-8")
    gdir = sysfs / "class/devfreq/17000000.gpu"
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "max_freq").write_text(f"{gpu_max_hz}\n", encoding="utf-8")
    (gdir / "cur_freq").write_text("306000000\n", encoding="utf-8")
    (gdir / "governor").write_text("nvhost_podgov\n", encoding="utf-8")
    tdir = sysfs / "class/thermal/thermal_zone0"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "type").write_text("tj-thermal\n", encoding="utf-8")
    (tdir / "temp").write_text(f"{tj_mc}\n", encoding="utf-8")

    etc_dir = root / "etc/nvpmodel"
    etc_dir.mkdir(parents=True, exist_ok=True)
    conf_path = etc_dir / conf_name
    conf_path.write_text(conf_text, encoding="utf-8")
    var_conf = root / "var_conf_file_path"
    var_conf.write_text(str(conf_path), encoding="utf-8")  # intentionally no trailing newline like real Jetson
    return sysfs, conf_path, var_conf


class Topic11StdlibContractTests(unittest.TestCase):
    def test_asset_plan_and_942_expected_keys(self):
        rows = load_asset_plan(ASSET_PLAN_CSV)
        self.assertEqual(len(rows), 30)
        self.assertEqual(len({r["run_id"] for r in rows}), 28)
        # Ensure CSV "0" parsed as False, not truthy string
        aca_q1 = next(r for r in rows if r["config_id"] == "aca_Q1_full")
        self.assertFalse(aca_q1["latency"])
        self.assertFalse(aca_q1["power"])
        self.assertTrue(aca_q1["trt"])
        self.assertFalse(aca_q1["discrete"])

        keys = build_expected_keys(rows)
        self.assertEqual(len(keys), 942)
        self.assertEqual(len(set(keys)), 942)
        self.assertEqual(sum(1 for k in keys if k[2] == "latency"), 666)
        self.assertEqual(sum(1 for k in keys if k[2] == "power"), 276)

    def test_protected_output_dirs_guard(self):
        for name in PROTECTED_OUTPUT_DIRS:
            target = PROJECT / "output" / "data" / name
            with self.assertRaises(PermissionError):
                assert_not_protected_output_dir(target, PROJECT)
            with self.assertRaises(PermissionError):
                assert_not_protected_output_dir(target / "sub.csv", PROJECT)
        # Topic 11 own dir is allowed
        assert_not_protected_output_dir(PROJECT / "output" / "data" / "topic11-jetson-edge-summary", PROJECT)

    def test_npy_v1_f32_roundtrip_and_negative_controls(self):
        with tempfile.TemporaryDirectory(prefix="t11-npy-") as tmp:
            p = Path(tmp) / "ok.npy"
            vals = [1.25, -2.5, 3.0, 4.75, 5.5, 6.0]
            raw = struct.pack("<6f", *vals)
            write_npy_v1_f32(p, (2, 3), raw)
            meta = read_npy_v1_f32_meta(p)
            self.assertEqual(meta["shape"], (2, 3))
            rows = list(iter_npy_v1_f32_rows(p, expected_shape=(2, 3)))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0][1], (1.25, -2.5, 3.0))
            self.assertEqual(rows[1][1], (4.75, 5.5, 6.0))

            # Reject NPY v2.0
            v2 = Path(tmp) / "v2.npy"
            v2.write_bytes(b"\x93NUMPY\x02\x00" + b"\x00" * 32)
            with self.assertRaises(ValueError):
                read_npy_v1_f32_meta(v2)

            # Reject object/pickle dtype '|O'
            obj_hdr = b"{'descr': '|O', 'fortran_order': False, 'shape': (2,), }\n"
            obj_p = Path(tmp) / "obj.npy"
            obj_p.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(obj_hdr)) + obj_hdr + b"\x00" * 8)
            with self.assertRaises(ValueError):
                read_npy_v1_f32_meta(obj_p)

            # Reject Fortran order
            f_hdr = b"{'descr': '<f4', 'fortran_order': True, 'shape': (2, 2), }\n"
            f_p = Path(tmp) / "fortran.npy"
            f_p.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(f_hdr)) + f_hdr + b"\x00" * 16)
            with self.assertRaises(ValueError):
                read_npy_v1_f32_meta(f_p)

            # Reject truncated payload
            trunc_p = Path(tmp) / "trunc.npy"
            trunc_p.write_bytes(write_npy_v1_f32_bytes((2, 3), raw)[:-4])
            with self.assertRaises(ValueError):
                read_npy_v1_f32_meta(trunc_p)

            # Reject oversized header (> 4096 bytes)
            big_p = Path(tmp) / "bighdr.npy"
            big_p.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", 5000) + b" " * 5000)
            with self.assertRaises(ValueError):
                read_npy_v1_f32_meta(big_p)

    def test_sample_cv_strict_less_than_10_percent(self):
        # Values with exact sample std / mean == 0.10: mean=10, sample std = 1.0 -> [9.0, 10.0, 11.0]
        cv_exact = sample_cv([9.0, 10.0, 11.0])
        self.assertAlmostEqual(cv_exact, 0.10, places=12)
        self.assertFalse(cv_exact < 0.10)
        self.assertTrue(sample_cv([9.5, 10.0, 10.5]) < 0.10)

    def test_python310_compatibility_and_stdlib_isolation(self):
        topic11_files = sorted((PROJECT / "scripts/remote_workflow/edge_benchmark").glob("*.py"))
        for fname in ("topic11_jetson_edge_plots.py", "topic11_jetson_edge_summary.py"):
            p = PROJECT / "scripts/remote_workflow" / fname
            self.assertTrue(p.is_file(), f"Missing required Topic 11 script: {p}")
            topic11_files.append(p)
        for path in topic11_files:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotEqual(node.attr, "file_digest", f"{path}:L{node.lineno} uses hashlib.file_digest")
                    self.assertNotEqual(node.attr, "trapezoid", f"{path}:L{node.lineno} uses NumPy 2.0+ trapezoid")
                    self.assertNotEqual(node.attr, "UTC", f"{path}:L{node.lineno} uses Python 3.11+ datetime.UTC")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "tomllib", f"{path} imports Python 3.11+ tomllib")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotEqual(node.module, "tomllib", f"{path} imports Python 3.11+ tomllib")

        # Verify summary, plots, and runner --help/CLI parsers use pure stdlib only
        code = (
            "import importlib.abc, sys\n"
            "class Block(importlib.abc.MetaPathFinder):\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname.split('.')[0] in {'matplotlib','numpy','scipy','torch','h5py','tensorrt','tomllib'}:\n"
            "            raise AssertionError(f'Forbidden import: {fullname}')\n"
            "sys.meta_path.insert(0, Block())\n"
            "from scripts.remote_workflow import topic11_jetson_edge_plots as p\n"
            "from scripts.remote_workflow import topic11_jetson_edge_summary as s\n"
            "from scripts.remote_workflow.edge_benchmark import jetson_runner as j\n"
            "p.build_arg_parser().parse_args(['--summary-dir', 'x'])\n"
            "s.build_parser().parse_args(['--raw-dir', 'x', '--output-dir', 'y'])\n"
            "j.build_parser().parse_args(['status', '--results-dir', 'x'])\n"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=PROJECT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


class Topic11RunnerControlTests(unittest.TestCase):
    def test_deterministic_mode_plan_15w_and_10w(self):
        rows = load_asset_plan(ASSET_PLAN_CSV)
        p15 = build_mode_plan(rows, "15W")
        p15_again = build_mode_plan(rows, "15W")
        self.assertEqual(p15["tasks"], p15_again["tasks"])
        self.assertEqual(p15["expected_count"], 471)
        self.assertEqual(p15["expected_latency_count"], 333)
        self.assertEqual(p15["expected_power_count"], 138)
        self.assertEqual({t["block_seed"] for t in p15["tasks"]}, {2027, 2028, 2029})

    def test_power_mode_hard_check_pass_and_rejections(self):
        with tempfile.TemporaryDirectory(prefix="t11-nvp-") as tmp:
            root = Path(tmp)
            # Valid 15W
            sysfs, conf, var_conf = _build_mock_jetson_sysfs(root / "ok15", cpu_max_khz=1_420_800)
            res = verify_power_mode_contract(
                "15W",
                sysfs_root=sysfs,
                etc_nvpmodel_conf=conf,
                var_conf_file_path=var_conf,
                nvpmodel_query_output="NV Power Mode: 15W\n2\n",
            )
            self.assertEqual(res["status"], "PASS", res)

            # Valid 10W
            sysfs10, conf10, var10 = _build_mock_jetson_sysfs(root / "ok10", cpu_max_khz=1_190_400)
            res10 = verify_power_mode_contract(
                "10W",
                sysfs_root=sysfs10,
                etc_nvpmodel_conf=conf10,
                var_conf_file_path=var10,
                nvpmodel_query_output="NV Power Mode: 10W\n1\n",
            )
            self.assertEqual(res10["status"], "PASS", res10)

            # Reject wrong 6-core template (0001_super.conf)
            sysfs_b, conf_b, var_b = _build_mock_jetson_sysfs(
                root / "bad_tpl", conf_name="nvpmodel_p3767_0001_super.conf"
            )
            bad1 = verify_power_mode_contract(
                "15W",
                sysfs_root=sysfs_b,
                etc_nvpmodel_conf=conf_b,
                var_conf_file_path=var_b,
                nvpmodel_query_output="NV Power Mode: 15W\n2\n",
            )
            self.assertEqual(bad1["status"], "FAIL")

            # Reject wrong CPU max freq (10W freq while expecting 15W)
            bad2 = verify_power_mode_contract(
                "15W",
                sysfs_root=sysfs10,
                etc_nvpmodel_conf=conf10,
                var_conf_file_path=var10,
                nvpmodel_query_output="NV Power Mode: 15W\n2\n",
            )
            self.assertEqual(bad2["status"], "FAIL")

            # Reject wrong online CPUs ("0-5")
            sysfs_c, conf_c, var_c = _build_mock_jetson_sysfs(root / "bad_cpu", online="0-5")
            bad3 = verify_power_mode_contract(
                "15W",
                sysfs_root=sysfs_c,
                etc_nvpmodel_conf=conf_c,
                var_conf_file_path=var_c,
                nvpmodel_query_output="NV Power Mode: 15W\n2\n",
            )
            self.assertEqual(bad3["status"], "FAIL")

    def test_single_writer_lock_marker_recovery_and_cooldown_timeout(self):
        with tempfile.TemporaryDirectory(prefix="t11-lock-") as tmp:
            root = Path(tmp)
            lock_p = root / ".runner.lock"
            with SingleWriterLock(lock_p, {"batch_id": "test"}):
                with self.assertRaises(RuntimeError):
                    SingleWriterLock(lock_p, {"batch_id": "dup"}).acquire()
            # Re-acquirable after release
            with SingleWriterLock(lock_p, {"batch_id": "after"}):
                pass

            # Marker integrity & corrupt raw digest detection
            mode_dir = root / "15W"
            att = mode_dir / "records/latency/1_cpu1_cpk_Q3_sparse/attempt_1"
            att.mkdir(parents=True)
            csv_p = att / "per_window.csv"
            csv_p.write_text("window_idx,wall_ms\n0,4.5\n", encoding="utf-8")
            meta_p = att / "meta.json"
            atomic_write_json(
                meta_p,
                {
                    "status": "PASS",
                    "valid": True,
                    "bundle_manifest_sha256": "a" * 64,
                    "file_sha256s": {"per_window.csv": sha256_file(csv_p)},
                },
            )
            task = {"power_mode": "15W", "round": 1, "kind": "latency", "backend": "cpu1", "config_id": "cpk_Q3_sparse"}
            mk_p = mode_dir / "markers" / marker_filename("latency", 1, "cpu1", "cpk_Q3_sparse")
            atomic_write_json(
                mk_p,
                {
                    "status": "COMPLETE",
                    "key": ["15W", 1, "latency", "cpu1", "cpk_Q3_sparse"],
                    "attempt_relpath": "records/latency/1_cpu1_cpk_Q3_sparse/attempt_1",
                    "meta_sha256": sha256_file(meta_p),
                },
            )
            self.assertTrue(verify_marker_valid(mode_dir, task, expected_bundle_sha="a" * 64)[0])
            self.assertFalse(verify_marker_valid(mode_dir, task, expected_bundle_sha="b" * 64)[0])
            csv_p.write_text("TAMPERED", encoding="utf-8")
            ok, reason = verify_marker_valid(mode_dir, task, expected_bundle_sha="a" * 64)
            self.assertFalse(ok)
            self.assertIn("raw_file_sha_mismatch", reason)

            # Cooldown timeout halt
            sysfs_hot, _, _ = _build_mock_jetson_sysfs(root / "hot", tj_mc=82000)
            cd = run_cooldown(
                root / "cd.csv", idle_tj_mean_c=45.0, min_s=0.1, max_s=0.2, margin_c=3.0, sysfs_root=sysfs_hot
            )
            self.assertFalse(cd["cooldown_passed"])


def _write_synthetic_historical_q3_csvs(root: Path) -> tuple[Path, Path, Path]:
    t08 = root / "topic08_main_matrix.csv"
    t08.write_text(
        "scope,variant,batch_size,mae_12p5pct_m,mae_100pct_m\n"
        "Q3,wo_bc_backbone,16,95.4,50.0\n"
        "Q3,complex_FreqConformer_LD,16,132.1,55.0\n",
        encoding="utf-8",
    )
    t09 = root / "topic09_main_matrix.csv"
    t09.write_text(
        "scope,variant,batch_size,mae_12p5pct_m,mae_100pct_m\n"
        "Q3,MTCL_Paper,16,71.1,48.0\n"
        "Q3,NiuFNN,16,188.2,70.0\n"
        "Q3,GRNN_periodic_blocked,,81.8,45.0\n"
        "Q3,Bartlett_MFP,,,306.6000485714286\n",
        encoding="utf-8",
    )
    t10 = root / "topic10_aggregated.csv"
    t10.write_text(
        "scope,model,stride,density_label,n_seeds,mae_mean_m,mae_sd_m\n"
        "Q3,CPK-Net,8,12.5%,3,79.37777714285714,4.2\n"
        "Q3,ACA_Author,8,12.5%,3,167.08247952380952,12.1\n"
        "Q3,LD_Paper,8,12.5%,3,115.6,9.5\n"
        "Q3,MTCL_Paper,8,12.5%,3,68.9,3.8\n",
        encoding="utf-8",
    )
    return t08, t09, t10


class Topic11PlotterContractTests(unittest.TestCase):
    def test_historical_q3_sparse_mae_loader(self):
        with tempfile.TemporaryDirectory(prefix="t11-hist-") as tmp:
            t08, t09, t10 = _write_synthetic_historical_q3_csvs(Path(tmp))
            hist = t11_plots.load_q3_sparse_historical_mae(t08, t09, t10)
            self.assertEqual(len(hist), 10)
            self.assertAlmostEqual(hist["CPK-Net"]["mae_m"], 79.37777714285714, places=6)
            self.assertAlmostEqual(hist["Bartlett MFP"]["mae_m"], 306.6000485714286, places=6)
            self.assertAlmostEqual(hist["ACA-Net (21-el)"]["mae_m"], 167.08247952380952, places=6)

        if t11_plots.DEFAULT_TOPIC08_CSV.is_file() and t11_plots.DEFAULT_TOPIC09_CSV.is_file() and t11_plots.DEFAULT_TOPIC10_CSV.is_file():
            hist_real = t11_plots.load_q3_sparse_historical_mae()
            self.assertEqual(len(hist_real), 10)
            self.assertAlmostEqual(hist_real["CPK-Net"]["mae_m"], 79.37777714285714, places=6)
            self.assertAlmostEqual(hist_real["Bartlett MFP"]["mae_m"], 306.6000485714286, places=6)
            self.assertAlmostEqual(hist_real["ACA-Net (21-el)"]["mae_m"], 167.08247952380952, places=6)

    def test_pareto_excludes_proxies_and_rejects_q1_cross_protocol(self):
        pts = [
            {"method": "CPK-Net", "config_id": "cpk_Q3_sparse", "protocol": "Q3", "power_mode": "15W", "backend": "cpu4", "latency_ms": 20.0, "mae_m": 79.4, "point_class": "direct_sparse", "is_proxy": False},
            {"method": "MTCL-Net (1-dom.)", "config_id": "mtcl_1dom_Q3_full", "protocol": "Q3", "power_mode": "15W", "backend": "cpu4", "latency_ms": 10.0, "mae_m": 71.1, "point_class": "isomorphic_proxy", "is_proxy": True},
            {"method": "GRNN (blocked)", "config_id": "grnn_Q3_sparse", "protocol": "Q3", "power_mode": "15W", "backend": "cpu4", "latency_ms": 5.0, "mae_m": 81.8, "point_class": "direct_sparse", "is_proxy": False},
        ]
        front = t11_plots.compute_empirical_pareto_front(pts)
        # Proxy must NEVER appear on empirical Pareto front even though it dominates both direct points!
        self.assertEqual([p["config_id"] for p in front], ["grnn_Q3_sparse", "cpk_Q3_sparse"])

        # Cross-protocol Q1 contamination must raise ValueError
        bad_pts = list(pts) + [
            {"method": "CPK-Net", "config_id": "cpk_Q1_sparse", "protocol": "Q1", "power_mode": "15W", "backend": "cpu4", "latency_ms": 2.0, "mae_m": 94.7, "point_class": "direct_sparse", "is_proxy": False}
        ]
        with self.assertRaises(ValueError):
            t11_plots.compute_empirical_pareto_front(bad_pts)

    def test_breakdown_never_plots_zero_watt_for_unmeasured_or_skipped(self):
        lat_rows = [
            {"power_mode": "15W", "round": 1, "backend": "cpu4", "config_id": "cpk_Q3_sparse", "stage_a_mean_ms": 2.0, "stage_b_mean_ms": 0.0, "stage_c_mean_ms": 8.0, "wall_mean_ms": 10.1, "overhead_gap_mean_ms": 0.1},
        ]
        pwr_rows = [
            {
                "power_mode": "15W",
                "round": 1,
                "backend": "cpu4",
                "config_id": "cpk_Q3_sparse",
                "idle_vdd_in_w": 5.0,
                "sustained_vdd_in_mean_w": 8.0,
                "sustained_delta_w": 3.0,
                "sustained_energy_mj_per_window": 30.0,
                "replay_1hz_skipped": "False",
                "replay_1hz_vdd_in_mean_w": 5.4,
                "replay_1hz_delta_w": 0.4,
                "replay_1hz_deadline_overrun": "False",
            },
            {
                "power_mode": "15W",
                "round": 1,
                "backend": "cpu4",
                "config_id": "aca_Q3_full",
                "idle_vdd_in_w": 5.0,
                "sustained_vdd_in_mean_w": 11.0,
                "sustained_delta_w": 6.0,
                "sustained_energy_mj_per_window": 9000.0,
                "replay_1hz_skipped": "True",
                "replay_1hz_vdd_in_mean_w": "",
                "replay_1hz_delta_w": "",
                "replay_1hz_deadline_overrun": "True",
            },
        ]
        bd = t11_plots.prepare_breakdown_data(
            lat_rows,
            pwr_rows,
            modes=("15W",),
            expected_power_keys=[
                ("15W", "cpu4", "cpk_Q3_sparse"),
                ("15W", "cpu4", "aca_Q3_full"),
                ("15W", "cpu4", "bartlett_Q3_fixed"),  # unmeasured!
            ],
        )
        bar_cids = {b["config_id"] for b in bd["power_1hz_bars"]}
        self.assertIn("cpk_Q3_sparse", bar_cids)
        self.assertNotIn("aca_Q3_full", bar_cids)
        self.assertNotIn("bartlett_Q3_fixed", bar_cids)
        self.assertTrue(any(s["config_id"] == "aca_Q3_full" for s in bd["power_1hz_skipped"]))
        self.assertTrue(any(u["config_id"] == "bartlett_Q3_fixed" for u in bd["power_unmeasured_omitted"]))

    def test_summary_gate_blocks_fail_status(self):
        with self.assertRaises(ValueError):
            t11_plots.validate_summary_gate({"status": "FAIL"})
        t11_plots.validate_summary_gate({"status": "PASS"})
        t11_plots.validate_summary_gate({"status": "FAIL"}, allow_failed_diagnostic=True)


@unittest.skipUnless(_HAS_NUMPY and _HAS_SCIPY, "numpy/scipy required")
class Topic11StreamingFrontendTests(unittest.TestCase):
    def test_q1_q3_aca_ld_mtcl_match_offline_and_q3_1ulp(self):
        import numpy as np
        from scripts.data_processing.aca_author_features import aca_author_features
        from scripts.data_processing.feature_math import pair_indices, scm_feature
        from scripts.data_processing.ld2022_study import FREQUENCIES as LD_HZ
        from scripts.data_processing.mtcl2026_study import extract_pressure
        from scripts.data_processing.simulation_bank import pressure_to_scm
        from scripts.remote_workflow.edge_benchmark.streaming_frontends import (
            AcaAuthorFrontend,
            LdNativeFrontend,
            MtclNativeFrontend,
            Q1ScmFrontend,
            Q3ScmFrontend,
            Q1_FREQ_BINS,
            Q3_FREQ_BINS,
            slice_bounds_local,
            verify_q3_ring_vs_cold_1ulp,
        )

        rng = np.random.default_rng(2026)
        # Synthetic 30 s buffer (enough for 12 contiguous Q3 windows + jump)
        buf = rng.standard_normal((21, 45_000)).astype(np.float64)
        pi, pj = pair_indices(21, diagonal=True)

        # Q1 exact parity
        fe_q1 = Q1ScmFrontend()
        s1, e1 = slice_bounds_local("q1_scm", 0)
        got_q1 = fe_q1.process_window_slice(buf[:, s1:e1])
        scm_ref, _ = scm_feature(buf[:, s1:e1], 1500, 1500, Q1_FREQ_BINS, pi, pj, fft_window="hann", center_snapshots=True)
        ref_q1 = np.stack((scm_ref.real, scm_ref.imag), axis=0)[None, ...].astype(np.float32)
        self.assertLessEqual(float(np.max(np.abs(got_q1 - ref_q1))), 1.0e-6)

        # Q3 streaming parity vs offline scm_feature AND <= 1 ULP ring vs cold + jump
        fe_q3 = Q3ScmFrontend()
        for k in range(5):
            sq, eq = slice_bounds_local("q3_scm", k)
            got_q3 = fe_q3.process_buffer_window(buf, k)
            scm_q3_ref, _ = scm_feature(buf[:, sq:eq], 1500, 750, Q3_FREQ_BINS, pi, pj, fft_window="hann", center_snapshots=True)
            ref_q3 = np.stack((scm_q3_ref.real, scm_q3_ref.imag), axis=0)[None, ...].astype(np.float32)
            self.assertLessEqual(float(np.max(np.abs(got_q3 - ref_q3))), 1.0e-6)
        ulp_res = verify_q3_ring_vs_cold_1ulp(buf, num_windows=6)
        self.assertEqual(ulp_res["status"], "PASS", ulp_res)
        self.assertLessEqual(ulp_res["max_ulp"], 1)

        # ACA-Author exact parity
        fe_aca = AcaAuthorFrontend()
        got_aca = fe_aca.process_window_slice(buf[:, s1:e1])
        ref_aca, _ = aca_author_features(buf[:, s1:e1], 1500)
        self.assertLessEqual(float(np.max(np.abs(got_aca["log_mel"][0] - ref_aca["log_mel"]))), 1.0e-6)
        self.assertLessEqual(float(np.max(np.abs(got_aca["gcc_phat"][0] - ref_aca["gcc_phat"]))), 1.0e-6)

        # LD-native exact parity
        fe_ld = LdNativeFrontend()
        got_ld = fe_ld.process_window_slice(buf[:, s1:e1])
        spec_ld = np.fft.rfft(buf[:, s1:e1], axis=-1)[:, LD_HZ]
        ref_ld = pressure_to_scm(spec_ld[None])[0].transpose(2, 0, 1)[None, ...]
        self.assertLessEqual(float(np.max(np.abs(got_ld - ref_ld))), 1.0e-6)

        # MTCL-native exact half-second slicing parity + 0.5s shift detection
        fe_mtcl = MtclNativeFrontend()
        sm, em = slice_bounds_local("mtcl_native", 0)
        self.assertEqual(sm, 5250)  # 3.5 s offset -> 3601.5 s (half-integer!)
        self.assertEqual(em - sm, 3000)
        got_mtcl, got_bins = fe_mtcl.process_buffer_window_with_bins(buf, 0)
        p_ref, b_ref = extract_pressure(buf[:, sm:em], [0], beta=8.6)
        ref_mtcl = pressure_to_scm(p_ref)[0].transpose(2, 0, 1)[None, ...]
        self.assertTrue(np.array_equal(got_bins, b_ref[0]))
        self.assertLessEqual(float(np.max(np.abs(got_mtcl - ref_mtcl))), 1.0e-6)
        # Shifting by 0.5 s (750 samples, simulating int(3601.5) truncation bug) produces large diff
        wrong_mtcl = fe_mtcl.process_window_slice(buf[:, sm - 750 : em - 750])
        self.assertGreater(float(np.max(np.abs(wrong_mtcl - ref_mtcl))), 1.0e-2)


@unittest.skipUnless(_HAS_TORCH, "torch required")
class Topic11WrapperAndBundleNegativeTests(unittest.TestCase):
    def test_all_static_wrappers_fp32_equivalence(self):
        import torch
        from scripts.network_training.grnn.model import GrnnRegressor
        from scripts.network_training.neural.models.audio_proto_kernel_net import AudioProtoKernelNet
        from scripts.network_training.neural.models.complex_bridge_proto_net import ComplexBridgeProtoNet
        from scripts.network_training.neural.models.complex_freq_conformer_ld import ComplexFreqConformerLD
        from scripts.network_training.neural.models.configs import (
            ScmAudioProtoKernelNetConfig,
            ScmComplexBridgeProtoNetConfig,
            ScmFreqConformerLdConfig,
            ScmNiuFnnConfig,
        )
        from scripts.network_training.neural.models.niu_fnn import NiuFNNRange
        from scripts.network_training.neural.paper_models.aca_author import AcaAuthorNet
        from scripts.network_training.neural.paper_models.author_configs import AcaAuthorConfig
        from scripts.network_training.neural.paper_models.configs import LabelDistributionConfig, MtclPaperConfig
        from scripts.network_training.neural.paper_models.ld import LabelDistributionCNN
        from scripts.network_training.neural.paper_models.mtcl import MtclPaperNet
        from scripts.remote_workflow.edge_benchmark.export_wrappers import (
            LoadedAsset,
            SplitGrnnRunner,
            build_static_wrapper,
            verify_wrapper_equivalence,
        )

        torch.manual_seed(2026)
        y_km = torch.tensor([[0.9], [1.2], [1.6], [2.0]], dtype=torch.float32)
        ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        mean_km, std_km = float(y_km.mean()), float(y_km.std(unbiased=False))

        # 1. CPK-Net
        cpk = ComplexBridgeProtoNet(ScmComplexBridgeProtoNetConfig(input_pairs=231, input_freq_bins=22, dropout=0.0))
        cpk.train()
        cpk.configure_training(y_km, mean_km, std_km, train_indices=ids)
        x_train = {"features": torch.randn(4, 2, 231, 22), "sample_id": ids}
        _, aux = cpk.forward_with_aux(x_train)
        _ = cpk.compute_loss(aux, (y_km - mean_km) / std_km, y_km)
        cpk.on_epoch_end()
        cpk.eval()
        a_cpk = LoadedAsset("cpk", "neural", "scm_complex_bridge_proto_net_range", Path("."), "0" * 64, {}, cpk, {"input_shape": [2, 231, 22]}, None, mean_km, std_km, False)
        eq_cpk = verify_wrapper_equivalence(a_cpk, build_static_wrapper(a_cpk))
        self.assertEqual(eq_cpk["status"], "PASS", eq_cpk)

        # 2. CPK-Base (Bridge A: use_bc_backbone=False)
        base = AudioProtoKernelNet(ScmAudioProtoKernelNetConfig(input_pairs=231, input_freq_bins=22, dropout=0.0, use_bc_backbone=False))
        base.train()
        base.configure_training(y_km, mean_km, std_km, train_indices=ids)
        _, aux_b = base.forward_with_aux(x_train)
        _ = base.compute_loss(aux_b, (y_km - mean_km) / std_km, y_km)
        base.on_epoch_end()
        base.eval()
        a_base = LoadedAsset("base", "neural", "scm_audio_proto_kernel_net_range", Path("."), "0" * 64, {}, base, {"input_shape": [2, 231, 22]}, None, mean_km, std_km, False)
        eq_base = verify_wrapper_equivalence(a_base, build_static_wrapper(a_base))
        self.assertEqual(eq_base["status"], "PASS", eq_base)

        # 3. Freq. Conformer (LD)
        freq = ComplexFreqConformerLD(ScmFreqConformerLdConfig(input_pairs=231, input_freq_bins=22, dropout=0.0)).eval()
        a_freq = LoadedAsset("freq", "neural", "scm_complex_freq_conformer_ld_range", Path("."), "0" * 64, {}, freq, {"input_shape": [2, 231, 22]}, None, mean_km, std_km, False)
        eq_freq = verify_wrapper_equivalence(a_freq, build_static_wrapper(a_freq))
        self.assertEqual(eq_freq["status"], "PASS", eq_freq)

        # 4. MTCL static Hermitian Gather+sign mask (<= 1e-6)
        mtcl = MtclPaperNet(MtclPaperConfig(input_pairs=231, input_freq_bins=12, dropout=0.0))
        mtcl.configure_training(y_km, mean_km, std_km)
        mtcl.eval()
        a_mtcl = LoadedAsset("mtcl", "nativeq-target", "MTCL_Paper", Path("."), "0" * 64, {}, mtcl, {"input_shape": [2, 231, 12]}, None, mean_km, std_km, False)
        eq_mtcl = verify_wrapper_equivalence(a_mtcl, build_static_wrapper(a_mtcl))
        self.assertEqual(eq_mtcl["status"], "PASS", eq_mtcl)
        self.assertLessEqual(eq_mtcl["hermitian_max_abs_diff"], 1.0e-6)

        # 5. LD logits wrapper
        ld = LabelDistributionCNN(LabelDistributionConfig(input_pairs=231, input_freq_bins=9, num_classes=16, hidden_features=64, base_channels=16, dropout=0.0))
        ld.configure_training(y_km, mean_km, std_km, train_indices=ids)
        ld.eval()
        a_ld = LoadedAsset("ld", "nativeq-target", "LD_Paper", Path("."), "0" * 64, {}, ld, {"input_shape": [2, 231, 9]}, None, mean_km, std_km, True)
        eq_ld = verify_wrapper_equivalence(a_ld, build_static_wrapper(a_ld))
        self.assertEqual(eq_ld["status"], "PASS", eq_ld)

        # 6. Niu-FNN logits wrapper
        niu = NiuFNNRange(ScmNiuFnnConfig(input_pairs=231, input_freq_bins=22, num_classes=16, hidden_size=32, dropout=0.0))
        niu.train()
        niu.configure_training(y_km, mean_km, std_km, train_indices=ids)
        niu.eval()
        a_niu = LoadedAsset("niu", "neural", "scm_niu_fnn_range", Path("."), "0" * 64, {}, niu, {"input_shape": [2, 231, 22]}, None, mean_km, std_km, True)
        eq_niu = verify_wrapper_equivalence(a_niu, build_static_wrapper(a_niu))
        self.assertEqual(eq_niu["status"], "PASS", eq_niu)

        # 7. ACA-Author dual-input matmul wrapper (1 sample to stay fast)
        aca = AcaAuthorNet(AcaAuthorConfig(input_pairs=231, input_freq_bins=22)).eval()
        a_aca = LoadedAsset("aca", "nativeq-target", "ACA_Author", Path("."), "0" * 64, {}, aca, {"input_shape": [2, 231, 22]}, None, mean_km, std_km, False)
        eq_aca = verify_wrapper_equivalence(a_aca, build_static_wrapper(a_aca), n_samples=1)
        self.assertEqual(eq_aca["status"], "PASS", eq_aca)

        # 8. SplitGrnnRunner exact match to GrnnRegressor.predict
        g = GrnnRegressor(spread=0.5, standardize_input=False, device="cpu")
        x_ref = torch.randn(10, 32)
        y_ref = torch.linspace(0.9, 2.1, 10).unsqueeze(1)
        g.fit_reference(x_ref, y_ref)
        q = torch.randn(1, 32)
        sr = SplitGrnnRunner(g, "cpu")
        self.assertTrue(torch.allclose(g.predict(q), sr.compute_on_device(q), atol=1e-6))

    def test_pack_haiqin_bundle_rejects_bad_sha_and_escaping_symlink(self):
        from scripts.remote_workflow.edge_benchmark.pack_haiqin_bundle import verify_initial_manifest

        with tempfile.TemporaryDirectory(prefix="t11-pack-") as tmp:
            ws = Path(tmp) / "ws"
            ws.mkdir()
            outside = Path(tmp) / "outside.h5"
            outside.write_text("escape", encoding="utf-8")
            rows = load_asset_plan(ASSET_PLAN_CSV)
            files_list = []
            seen = set()
            for r in rows:
                for col in ("artifact_relpath", "test_h5_relpath", "prediction_relpath"):
                    rel = r[col]
                    if rel in seen:
                        continue
                    seen.add(rel)
                    p = ws / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(f"dummy:{rel}", encoding="utf-8")
                    files_list.append({"relpath": rel, "sha256": sha256_file(p), "size_bytes": p.stat().st_size})
            init_m = Path(tmp) / "init.json"
            atomic_write_json(init_m, {"files": files_list, "configs": rows})
            # Bad prediction SHA (doesn't match CSV's real prediction_sha256) must fail!
            with self.assertRaises(ValueError):
                verify_initial_manifest(ws, ASSET_PLAN_CSV, init_m)
            # Escaping symlink must fail!
            first_h5 = ws / rows[0]["test_h5_relpath"]
            first_h5.unlink()
            first_h5.symlink_to(outside)
            with self.assertRaises(ValueError):
                verify_initial_manifest(ws, ASSET_PLAN_CSV, init_m)


_HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


class Topic11SummaryAuditorAndEndToEndTests(unittest.TestCase):
    """Independent pure-stdlib auditor + negative controls + plotter schema handoff."""

    def test_compare_npy_v1_f32_positive_and_negative_controls(self):
        from scripts.remote_workflow.topic11_jetson_edge_summary import compare_npy_v1_f32_files

        with tempfile.TemporaryDirectory(prefix="t11-aud-npy-") as tmp:
            root = Path(tmp)
            a = root / "a.npy"
            b = root / "b.npy"
            vals_a = [0.1, 0.9, 0.2, 0.8, 0.7, 0.3]
            vals_b = [0.1, 0.90001, 0.2, 0.79999, 0.7, 0.3]
            write_npy_v1_f32(a, (3, 2), struct.pack("<6f", *vals_a))
            write_npy_v1_f32(b, (3, 2), struct.pack("<6f", *vals_b))
            res = compare_npy_v1_f32_files(b, a, expected_leading_dim=3, expected_exact_shape=(3, 2))
            self.assertLess(res["max_abs_diff"], 1e-4)
            self.assertEqual(res["argmax_flip_count"], 0)

            # NaN payload must raise ValueError
            nan_p = root / "nan.npy"
            write_npy_v1_f32(nan_p, (3, 2), struct.pack("<6f", float("nan"), 0.9, 0.2, 0.8, 0.7, 0.3))
            with self.assertRaises(ValueError):
                compare_npy_v1_f32_files(nan_p, a, expected_leading_dim=3)

            # Shape mismatch must raise ValueError
            bad_shape = root / "bad_shape.npy"
            write_npy_v1_f32(bad_shape, (2, 3), struct.pack("<6f", *vals_a))
            with self.assertRaises(ValueError):
                compare_npy_v1_f32_files(bad_shape, a, expected_leading_dim=3)

    def test_latency_and_power_recompute_negative_controls(self):
        from scripts.remote_workflow.topic11_jetson_edge_summary import (
            _aggregate_latency_and_cv,
            _aggregate_power_and_cv,
            _recompute_latency_attempt,
            _recompute_power_attempt,
        )

        with tempfile.TemporaryDirectory(prefix="t11-aud-neg-") as tmp:
            root = Path(tmp)
            plan_rows = load_asset_plan(ASSET_PLAN_CSV)
            plan_by_id = {r["config_id"]: r for r in plan_rows}
            cpk_row = plan_by_id["cpk_Q3_sparse"]
            fid_ok = {("cpk_Q3_sparse", "cpu4"): {"status": "PASS", "engine_sha256": None}}
            b_info = {"bundle_manifest_sha256": None}

            # 1. Missing 1 window (699 rows instead of 700) fails latency recomputation
            lat_dir = root / "lat_699"
            lat_dir.mkdir()
            p_csv = lat_dir / "per_window.csv"
            lines = ["window_idx,window_center_s,stage_a_ms,stage_b_ms,stage_c_ms,wall_ms,overhead_gap_ms,rtf,overrun,pred_range_km"]
            for i in range(699):
                lines.append(f"{i},{3602.5+i},1.0,0.0,4.0,5.0,0.0,0.005,0,2.5")
            p_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
            meta_lat = {
                "sampling_mode": "full_700",
                "file_sha256s": {"per_window.csv": sha256_file(p_csv)},
            }
            _, errs = _recompute_latency_attempt(
                lat_dir,
                meta_lat,
                mode="15W",
                rnd=1,
                backend="cpu4",
                cid="cpk_Q3_sparse",
                prow=cpk_row,
                slow_probe_info={"probes": {}, "equidistant_100_indices": []},
                formal_fidelity_by_key=fid_ok,
                bundle_info=b_info,
            )
            self.assertTrue(any("699" in e or "700" in e for e in errs), errs)

            # 2. Tampered per_window.csv vs file_sha256s fails
            meta_bad_sha = {
                "sampling_mode": "full_700",
                "file_sha256s": {"per_window.csv": "0" * 64},
            }
            _, errs_sha = _recompute_latency_attempt(
                lat_dir,
                meta_bad_sha,
                mode="15W",
                rnd=1,
                backend="cpu4",
                cid="cpk_Q3_sparse",
                prow=cpk_row,
                slow_probe_info={"probes": {}, "equidistant_100_indices": []},
                formal_fidelity_by_key=fid_ok,
                bundle_info=b_info,
            )
            self.assertTrue(any("SHA256" in e for e in errs_sha), errs_sha)

            # 3. Power: empty steady-state interval (all samples < 15 s) and 0.0 W rejected
            pwr_dir = root / "pwr_bad"
            pwr_dir.mkdir()
            ina = pwr_dir / "sustained_ina3221.csv"
            ina.write_text(
                "mono_s,vdd_in_mv,vdd_in_ma,vdd_in_w,vdd_cpu_gpu_cv_mv,vdd_cpu_gpu_cv_ma,vdd_cpu_gpu_cv_w,vdd_soc_mv,vdd_soc_ma,vdd_soc_w\n"
                "100.0,19000,0,0.0,19000,0,0.0,19000,0,0.0\n"
                "105.0,19000,0,0.0,19000,0,0.0,19000,0,0.0\n",
                encoding="utf-8",
            )
            sw = pwr_dir / "sustained_windows.csv"
            sw.write_text("seq_idx,window_idx,start_mono_s,stop_mono_s,wall_ms,pred_range_km\n0,0,100.0,101.0,1000.0,2.5\n", encoding="utf-8")
            sg = pwr_dir / "sustained_gpufreq.csv"
            sg.write_text("mono_s,gpu_cur_freq_hz,tj_c,cpu_max_cur_khz\n100.0,612000000,48.0,1420800\n", encoding="utf-8")
            cd = pwr_dir / "cooldown_thermal.csv"
            cd.write_text("mono_s,elapsed_s,tj_c,vdd_in_w\n200.0,0.0,50.0,5.0\n235.0,35.0,44.0,5.0\n", encoding="utf-8")
            meta_pwr = {
                "sustained_start_mono_s": 100.0,
                "sustained_stop_mono_s": 160.0,
                "steady_start_mono_s": 115.0,
                "steady_stop_mono_s": 160.0,
                "replay_1hz_skipped": True,
                "baseline_id": "b1",
                "file_sha256s": {
                    "sustained_ina3221.csv": sha256_file(ina),
                    "sustained_windows.csv": sha256_file(sw),
                    "sustained_gpufreq.csv": sha256_file(sg),
                    "cooldown_thermal.csv": sha256_file(cd),
                },
            }
            _, p_errs = _recompute_power_attempt(
                pwr_dir,
                meta_pwr,
                mode="15W",
                rnd=1,
                backend="cpu4",
                cid="cpk_Q3_sparse",
                prow=cpk_row,
                baselines_by_id={
                    "b1": {
                        "baseline_id": "b1",
                        "power_mode": "15W",
                        "vdd_in_w_mean": 4.5,
                        "vdd_cpu_gpu_cv_w_mean": 1.0,
                        "vdd_soc_w_mean": 1.2,
                        "tj_c_mean": 42.0,
                    }
                },
                formal_fidelity_by_key=fid_ok,
                bundle_info=b_info,
            )
            self.assertTrue(len(p_errs) >= 2, p_errs)

            # 4. Exact CV == 0.10 must FAIL strictly (< 0.10 required)
            cv_failures: list[str] = []
            fake_lat = [
                {
                    "power_mode": "15W",
                    "round": r,
                    "backend": "cpu4",
                    "config_id": "cpk_Q3_sparse",
                    "method": "CPK-Net",
                    "protocol": "Q3",
                    "density": "12.5%",
                    "asset_kind": "neural",
                    "model": "complex_BridgeProtoNet",
                    "run_id": plan_by_id["cpk_Q3_sparse"]["run_id"],
                    "sampling_mode": "full_700",
                    "n_windows": 700,
                    "mean_wall_ms": v,
                    "median_wall_ms": v,
                    "p95_wall_ms": v,
                    "p99_wall_ms": v,
                    "max_wall_ms": v,
                    "stage_a_mean_ms": 1.0,
                    "stage_b_mean_ms": 0.0,
                    "stage_c_mean_ms": v - 1.0,
                    "rtf_mean": v / 1000.0,
                    "rtf_max": v / 1000.0,
                    "overrun_count": 0,
                    "zero_overrun_full_replay": True,
                }
                for r, v in ((1, 9.0), (2, 10.0), (3, 11.0))  # exact sample_cv == 0.10!
            ]
            agg, lat_cv_fails = _aggregate_latency_and_cv(fake_lat, plan_rows, plan_by_id, ("15W",), cv_failures)
            self.assertEqual(len(agg), 1)
            self.assertFalse(agg[0]["cv_passed"])
            self.assertTrue(
                any(f.get("config_id") == "cpk_Q3_sparse" and f.get("backend") == "cpu4" for f in lat_cv_fails),
                lat_cv_fails[:3],
            )
            self.assertTrue(any("CV" in f or "cv" in f.lower() for f in cv_failures), cv_failures[:3])

            # Power exact CV == 0.10 also fails
            p_cv_failures: list[str] = []
            fake_pwr = [
                {
                    "power_mode": "15W",
                    "round": r,
                    "backend": "cpu4",
                    "config_id": "cpk_Q3_sparse",
                    "method": "CPK-Net",
                    "protocol": "Q3",
                    "density": "12.5%",
                    "asset_kind": "neural",
                    "model": "complex_BridgeProtoNet",
                    "run_id": plan_by_id["cpk_Q3_sparse"]["run_id"],
                    "idle_vdd_in_w": 5.0,
                    "sustained_vdd_in_mean_w": v,
                    "sustained_delta_w": v - 5.0,
                    "sustained_mean_wall_ms": 10.0,
                    "sustained_energy_mj_per_window": (v - 5.0) * 10.0,
                    "replay_1hz_skipped": False,
                    "replay_1hz_deadline_overrun": False,
                    "replay_1hz_vdd_in_mean_w": 5.5,
                    "replay_1hz_delta_w": 0.5,
                    "replay_1hz_actual_hz": 1.0,
                    "max_tj_c": 52.0,
                    "max_gpu_freq_mhz": 612.0,
                    "max_cpu_freq_mhz": 1420.8,
                }
                for r, v in ((1, 9.0), (2, 10.0), (3, 11.0))
            ]
            p_agg, pwr_cv_fails = _aggregate_power_and_cv(fake_pwr, plan_rows, plan_by_id, ("15W",), p_cv_failures)
            self.assertEqual(len(p_agg), 1)
            self.assertFalse(p_agg[0]["cv_passed"])
            self.assertTrue(
                any(f.get("config_id") == "cpk_Q3_sparse" and f.get("backend") == "cpu4" for f in pwr_cv_fails),
                pwr_cv_fails[:3],
            )
            self.assertTrue(any("CV" in f or "cv" in f.lower() for f in p_cv_failures), p_cv_failures[:3])

    def test_protected_dir_guard_in_auditor_and_plotter_schema_handoff(self):
        from scripts.remote_workflow.topic11_jetson_edge_summary import audit_topic11_results

        # Guard must reject writing to any of the 10 protected historical output directories
        with self.assertRaises(PermissionError):
            audit_topic11_results(
                raw_dir=PROJECT / "output",
                output_dir=PROJECT / "output/data/topic10-complete-sparse-summary",
                modes=("15W",),
            )

        # Verify exact schema handoff: CSV rows shaped identically to topic11_jetson_edge_summary.py
        # feed cleanly into topic11_jetson_edge_plots.py (and render 300-DPI PNGs when matplotlib exists)
        with tempfile.TemporaryDirectory(prefix="t11-handoff-") as tmp:
            root = Path(tmp)
            sdir = root / "summary"
            sdir.mkdir()
            fdir = root / "figures"
            fdir.mkdir()

            atomic_write_json(sdir / "summary.json", {"status": "PROVISIONAL_PASS", "modes": ["15W", "10W"]})
            (sdir / "static_footprint.csv").write_text(
                "config_id,method,protocol,density,asset_kind,model,run_id,fp32_active_deploy_bytes,fp32_active_deploy_mib,under_1mib_fp32\n"
                "cpk_Q3_sparse,CPK-Net,Q3,12.5%,neural,complex_BridgeProtoNet,r1,680000,0.6485,True\n"
                "base_Q3_sparse,CPK-Base,Q3,12.5%,neural,audio_ProtoKernelNet,r2,490000,0.4673,True\n"
                "grnn_Q3_sparse,GRNN (blocked),Q3,12.5%,grnn,GRNN,r3,1200000,1.1444,False\n"
                "aca_Q3_full,ACA-Net (21-el),Q3,100%,nativeq-target,ACA_Author,r4,161747524,154.2545,False\n",
                encoding="utf-8",
            )
            (sdir / "fidelity_s5_test.csv").write_text(
                "config_id,method,protocol,density,asset_kind,model,run_id,discrete,backend,is_formal,precision_actual,num_windows,mae_m,rmse_m,ref_mae_m,delta_mae_m,abs_delta_mae_m,p99_abs_diff_m,max_abs_diff_m,max_score_abs_diff,score_argmax_flip_count,bin_flip_count,max_jump_m,fallback_used,protected_fp32_layer_count,engine_sha256,engine_size_bytes,pred_csv_relpath,status,fail_reason\n"
                "cpk_Q3_sparse,CPK-Net,Q3,12.5%,neural,complex_BridgeProtoNet,r1,0,gpu_static,1,fp32,700,79.38,105.0,79.38,0.0,0.0,0.001,0.002,,,,0,False,0,,,fidelity/predictions/cpk_Q3_sparse__gpu_static.csv,PASS,\n"
                "cpk_Q3_sparse,CPK-Net,Q3,12.5%,neural,complex_BridgeProtoNet,r1,0,trt_fp32,1,fp32,700,79.38,105.0,79.38,0.0,0.0,0.001,0.002,,,,0,False,0,aaa,1000,fidelity/predictions/cpk_Q3_sparse__trt_fp32.csv,PASS,\n"
                "cpk_Q3_sparse,CPK-Net,Q3,12.5%,neural,complex_BridgeProtoNet,r1,0,trt_fp16_probe,0,fp16,700,82.0,108.0,79.38,2.62,2.62,8.0,15.0,,,,0,False,0,bbb,600,fidelity/predictions/cpk_Q3_sparse__trt_fp16_probe.csv,FAIL,abs_delta_mae>0.5\n"
                "cpk_Q3_sparse,CPK-Net,Q3,12.5%,neural,complex_BridgeProtoNet,r1,0,trt_accel,1,mixed_fp16_fp32,700,79.42,105.1,79.38,0.04,0.04,0.2,0.5,,,,0,True,12,ccc,750,fidelity/predictions/cpk_Q3_sparse__trt_accel.csv,PASS,\n",
                encoding="utf-8",
            )
            (sdir / "latency_summary.csv").write_text(
                "power_mode,round,kind,backend,config_id,method,protocol,density,asset_kind,model,run_id,attempt,block_seed,sampling_mode,is_slow_sampled,slow_probe_mean_ms,n_windows,quantile_method,mean_wall_ms,median_wall_ms,p95_wall_ms,p99_wall_ms,max_wall_ms,stage_a_mean_ms,stage_a_p99_ms,stage_b_mean_ms,stage_b_p99_ms,stage_c_mean_ms,stage_c_p99_ms,rtf_mean,rtf_max,overrun_count,zero_overrun_full_replay,mean_abs_sum_gap_ms,max_abs_sum_gap_ms,engine_sha256,attempt_relpath\n"
                "15W,1,latency,cpu4,cpk_Q3_sparse,CPK-Net,Q3,12.5%,neural,complex_BridgeProtoNet,r1,1,2027,full_700,False,,700,linear_inclusive_r7,12.5,12.4,13.0,13.5,14.2,2.0,2.2,0.0,0.0,10.3,11.0,0.0125,0.0142,0,True,0.2,0.3,,records/latency/1_cpu4_cpk_Q3_sparse/attempt_1\n"
                "15W,1,latency,trt_accel,cpk_Q3_sparse,CPK-Net,Q3,12.5%,neural,complex_BridgeProtoNet,r1,1,2027,full_700,False,,700,linear_inclusive_r7,4.2,4.1,4.5,4.8,5.1,2.0,2.2,0.2,0.3,1.9,2.2,0.0042,0.0051,0,True,0.1,0.2,ccc,records/latency/1_trt_accel_cpk_Q3_sparse/attempt_1\n"
                "15W,1,latency,cpu4,grnn_Q3_sparse,GRNN (blocked),Q3,12.5%,grnn,GRNN,r3,1,2027,full_700,False,,700,linear_inclusive_r7,6.0,5.9,6.4,6.8,7.1,2.0,2.2,0.0,0.0,3.9,4.4,0.006,0.0071,0,True,0.1,0.2,,records/latency/1_cpu4_grnn_Q3_sparse/attempt_1\n"
                "15W,1,latency,cpu4,aca_Q3_full,ACA-Net (21-el),Q3,100%,nativeq-target,ACA_Author,r4,1,2027,full_700,False,,700,linear_inclusive_r7,1250.0,1245.0,1300.0,1320.0,1350.0,15.0,16.0,0.0,0.0,1230.0,1290.0,1.25,1.35,700,False,5.0,8.0,,records/latency/1_cpu4_aca_Q3_full/attempt_1\n"
                "10W,1,latency,trt_accel,cpk_Q3_sparse,CPK-Net,Q3,12.5%,neural,complex_BridgeProtoNet,r1,1,2027,full_700,False,,700,linear_inclusive_r7,5.4,5.3,5.8,6.1,6.5,2.6,2.8,0.2,0.3,2.5,2.9,0.0054,0.0065,0,True,0.1,0.2,ccc,records/latency/1_trt_accel_cpk_Q3_sparse/attempt_1\n",
                encoding="utf-8",
            )
            (sdir / "power_telemetry.csv").write_text(
                "power_mode,round,kind,backend,config_id,method,protocol,density,asset_kind,model,run_id,attempt,block_seed,baseline_id,idle_vdd_in_w,idle_vdd_cpu_gpu_cv_w,idle_vdd_soc_w,idle_tj_c,steady_start_mono_s,steady_stop_mono_s,sustained_ina_samples,sustained_steady_windows,sustained_vdd_in_mean_w,sustained_vdd_in_std_w,sustained_vdd_cpu_gpu_cv_mean_w,sustained_vdd_soc_mean_w,sustained_delta_w,sustained_mean_wall_ms,sustained_energy_mj_per_window,fast_check_10win_mean_ms,replay_1hz_skipped,replay_1hz_skip_proof_valid,replay_1hz_skip_reason,replay_steady_start_mono_s,replay_steady_stop_mono_s,replay_1hz_ina_samples,replay_1hz_window_count,replay_1hz_vdd_in_mean_w,replay_1hz_vdd_in_std_w,replay_1hz_vdd_cpu_gpu_cv_mean_w,replay_1hz_vdd_soc_mean_w,replay_1hz_delta_w,replay_1hz_deadline_overrun,replay_1hz_overrun_count,replay_1hz_actual_hz,max_tj_c,max_gpu_freq_mhz,max_cpu_freq_mhz,cooldown_duration_s,cooldown_end_tj_c,cooldown_passed,engine_sha256,attempt_relpath\n"
                "15W,1,power,trt_accel,cpk_Q3_sparse,CPK-Net,Q3,12.5%,neural,complex_BridgeProtoNet,r1,1,2027,b15,4.8,0.9,1.2,42.0,115.0,160.0,225,9000,7.5,0.1,3.2,1.5,2.7,4.2,11.34,,False,True,,215.0,260.0,900,45,5.1,0.08,1.1,1.2,0.3,False,0,1.0,51.0,612.0,1420.8,35.0,44.0,True,ccc,records/power/1_trt_accel_cpk_Q3_sparse/attempt_1\n"
                "10W,1,power,trt_accel,cpk_Q3_sparse,CPK-Net,Q3,12.5%,neural,complex_BridgeProtoNet,r1,1,2027,b10,4.5,0.8,1.1,41.0,115.0,160.0,225,7500,6.6,0.1,2.4,1.3,2.1,5.4,11.34,,False,True,,215.0,260.0,900,45,4.7,0.06,0.9,1.1,0.2,False,0,1.0,49.0,612.0,1190.4,35.0,43.0,True,ccc,records/power/1_trt_accel_cpk_Q3_sparse/attempt_1\n"
                "15W,1,power,cpu4,aca_Q3_full,ACA-Net (21-el),Q3,100%,nativeq-target,ACA_Author,r4,1,2027,b15,4.8,0.9,1.2,42.0,115.0,160.0,225,36,11.2,0.2,6.5,1.5,6.4,1250.0,8000.0,1240.0,True,True,overrun,,,,,,,,,,True,,,58.0,612.0,1420.8,45.0,44.5,True,,records/power/1_cpu4_aca_Q3_full/attempt_1\n",
                encoding="utf-8",
            )

            t08, t09, t10 = _write_synthetic_historical_q3_csvs(root)
            inputs = t11_plots.load_summary_inputs(sdir, topic08_csv=t08, topic09_csv=t09, topic10_csv=t10)
            bd = t11_plots.prepare_breakdown_data(inputs["latency_summary"], inputs["power_telemetry"])
            self.assertTrue(any(b["config_id"] == "cpk_Q3_sparse" and b["energy_mj_per_window"] > 0 for b in bd["energy_bars"]))
            self.assertTrue(any(b["config_id"] == "cpk_Q3_sparse" and b["total_power_w"] > 0 for b in bd["power_1hz_bars"]))
            self.assertTrue(any(s["config_id"] == "aca_Q3_full" for s in bd["power_1hz_skipped"]))
            self.assertFalse(any(b["config_id"] == "aca_Q3_full" for b in bd["power_1hz_bars"]))

            fid_th = t11_plots.prepare_fidelity_thermal_data(inputs["fidelity_s5"], inputs["power_telemetry"])
            self.assertEqual(fid_th["thermal_config_id"], "cpk_Q3_sparse")
            self.assertEqual(fid_th["thermal_backend"], "trt_accel")
            self.assertTrue(any(d["config_id"] == "cpk_Q3_sparse" and d["probe_failed"] and not d["final_failed"] for d in fid_th["fp16_diagnostics"]))

            if _HAS_MATPLOTLIB:
                rendered = t11_plots.generate_all_figures(
                    sdir, fdir, topic08_csv=t08, topic09_csv=t09, topic10_csv=t10, dpi=300
                )
                self.assertEqual(len(rendered), 3)
                for item in rendered:
                    dpi_info = t11_plots.verify_png_dpi(item["path"], expected_dpi=300)
                    self.assertAlmostEqual(dpi_info["dpi_x"], 300.0, delta=1.5)
                    self.assertAlmostEqual(dpi_info["dpi_y"], 300.0, delta=1.5)


class Topic11DualReferenceIeeeGateTests(unittest.TestCase):
    """Verify dual-reference haiqin IEEE FP32 audit never weakens thresholds or masks real errors."""

    def test_dual_reference_summary_auditor_positive_and_negative_controls(self) -> None:
        from scripts.remote_workflow import topic11_jetson_edge_summary as t11_sum
        from scripts.remote_workflow.edge_benchmark import (
            FIRST_WINDOW_CENTER_S,
            WINDOW_COUNT,
            load_asset_plan,
            sha256_file,
        )

        plan_rows = load_asset_plan(ASSET_PLAN_CSV)
        plan_by_id = {r["config_id"]: r for r in plan_rows}
        target_cid = "mtcl_ft_Q3_full"
        prow = plan_by_id[target_cid]

        def _write_pred_csv(path: Path, preds_km: list[float], refs_km: list[float] | None = None) -> str:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n")
                if refs_km is None:
                    w.writerow(["window_idx", "source_segment_idx", "window_center_s", "true_range_km", "pred_range_km"])
                    for k in range(WINDOW_COUNT):
                        w.writerow([k, 1, f"{FIRST_WINDOW_CENTER_S + k:.1f}", "2.000000000", f"{preds_km[k]:.9f}"])
                else:
                    w.writerow(
                        [
                            "window_idx",
                            "source_segment_idx",
                            "window_center_s",
                            "true_range_km",
                            "pred_range_km",
                            "ref_range_km",
                            "abs_err_true_m",
                            "abs_diff_ref_m",
                        ]
                    )
                    for k in range(WINDOW_COUNT):
                        ep = abs(preds_km[k] - 2.0) * 1000.0
                        dr = abs(preds_km[k] - refs_km[k]) * 1000.0
                        w.writerow(
                            [
                                k,
                                1,
                                f"{FIRST_WINDOW_CENTER_S + k:.1f}",
                                "2.000000000",
                                f"{preds_km[k]:.9f}",
                                f"{refs_km[k]:.9f}",
                                f"{ep:.6f}",
                                f"{dr:.6f}",
                            ]
                        )
            return sha256_file(path)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle = root / "bundle"
            raw = root / "raw"
            hist_preds = [2.100] * WINDOW_COUNT
            ieee_preds = [2.100] * WINDOW_COUNT
            ieee_preds[0] = 2.1017  # +1.7 m TF32 vs IEEE discrepancy on window 0
            hist_path = bundle / prow["prediction_relpath"]
            hist_sha = _write_pred_csv(hist_path, hist_preds)
            ieee_rel = f"supplementary/haiqin_ieee_fp32_refs/{target_cid}_ieee_fp32.csv"
            ieee_sha = _write_pred_csv(bundle / ieee_rel, ieee_preds)

            # Keep full 30-row plan (116 formal fidelity keys) and override target_cid's prediction_sha256
            full_plan = [dict(r) for r in plan_rows]
            for r in full_plan:
                if r["config_id"] == target_cid:
                    r["prediction_sha256"] = hist_sha
            full_by_id = {r["config_id"]: r for r in full_plan}

            def _run_case(
                *,
                jetson_preds: list[float],
                verified_origin: bool,
                repro_max_m: float = 0.0005,
                gap_flag: bool = True,
            ) -> tuple[list[dict[str, object]], list[str]]:
                case_raw = raw / f"case_{verified_origin}_{repro_max_m}_{gap_flag}_{jetson_preds[0]:.6f}"
                fid_dir = case_raw / "fidelity"
                (fid_dir / "frontend_checks.json").parent.mkdir(parents=True, exist_ok=True)
                (fid_dir / "frontend_checks.json").write_text(
                    json.dumps(
                        {
                            "status": "PASS",
                            "frontends": {
                                k: {"status": "PASS", "max_abs_diff": 0.0, "num_windows": WINDOW_COUNT}
                                for k in ("q1_scm", "q3_scm", "aca_author", "ld_native", "mtcl_native")
                            },
                            "q3_ring_1ulp": {"status": "PASS", "max_ulp": 0},
                        }
                    ),
                    encoding="utf-8",
                )
                for be in ("cpu_fp32", "gpu_native_fp32"):
                    pcsv = fid_dir / "predictions" / f"{target_cid}__{be}.csv"
                    psha = _write_pred_csv(pcsv, jetson_preds, refs_km=hist_preds)
                    rpath = fid_dir / "records" / f"{target_cid}__{be}.json"
                    rpath.parent.mkdir(parents=True, exist_ok=True)
                    rpath.write_text(
                        json.dumps(
                            {
                                "config_id": target_cid,
                                "backend": be,
                                "pred_csv_sha256": psha,
                                "precision_actual": "fp32_no_tf32",
                                "fp32_info": {"matmul_allow_tf32": False, "cudnn_allow_tf32": False},
                            }
                        ),
                        encoding="utf-8",
                    )
                bundle_info = {
                    "bundle_manifest_sha256": None,
                    "haiqin_ieee_fp32_references": {
                        target_cid: {
                            "config_id": target_cid,
                            "csv_relpath": ieee_rel,
                            "csv_sha256": ieee_sha,
                            "historical_tf32_provenance_gap": gap_flag,
                            "tf32_repro_check": {
                                "abs_delta_mae_m": 0.0001,
                                "max_abs_diff_m": repro_max_m,
                                "verified_tf32_origin": verified_origin,
                            },
                        }
                    },
                }
                fails: list[str] = []
                rows_out, _, _, _ = t11_sum._audit_fidelity(
                    case_raw, bundle, full_plan, full_by_id, bundle_info, fails
                )
                target_rows = [
                    r
                    for r in rows_out
                    if r["config_id"] == target_cid and r["backend"] in ("cpu_fp32", "gpu_native_fp32")
                ]
                target_fails = [f for f in fails if f"fidelity:{target_cid}/cpu_fp32" in f or f"fidelity:{target_cid}/gpu_native_fp32" in f]
                return target_rows, target_fails

            # Case 1: Verified TF32 gap + exact Jetson IEEE match (0.001 m diff) -> PASS via dual_ref, hist FAIL preserved
            jetson_good = list(ieee_preds)
            jetson_good[0] += 1.0e-6  # +0.001 m
            r_ok, f_ok = _run_case(jetson_preds=jetson_good, verified_origin=True)
            self.assertEqual(len(r_ok), 2)
            self.assertEqual(f_ok, [])
            for r in r_ok:
                self.assertEqual(r["status"], "PASS")
                self.assertEqual(r["gate_basis"], "haiqin_ieee_fp32_dual_ref")
                self.assertEqual(r["status_vs_historical_csv"], "FAIL")
                self.assertEqual(r["status_vs_haiqin_ieee_fp32"], "PASS")
                self.assertLess(float(r["max_abs_diff_vs_ieee_m"]), 0.01)
                self.assertGreater(float(r["max_abs_diff_m"]), 1.5)

            # Case 2: Verified TF32 gap + genuine Jetson error (+0.8 m vs haiqin IEEE) -> MUST FAIL
            jetson_bad = list(ieee_preds)
            jetson_bad[0] += 0.0008  # +0.8 m
            r_bad, f_bad = _run_case(jetson_preds=jetson_bad, verified_origin=True)
            self.assertEqual(len(f_bad), 2)
            for r in r_bad:
                self.assertEqual(r["status"], "FAIL")
                self.assertEqual(r["status_vs_haiqin_ieee_fp32"], "FAIL")

            # Case 3: Unverified TF32 origin -> MUST FAIL even if Jetson matches haiqin IEEE
            r_unv, f_unv = _run_case(jetson_preds=jetson_good, verified_origin=False)
            self.assertEqual(len(f_unv), 2)
            for r in r_unv:
                self.assertEqual(r["status"], "FAIL")

            # Case 4: TF32 reproduction exceeded 0.005 m -> MUST FAIL even if flag claims True
            r_hi, f_hi = _run_case(jetson_preds=jetson_good, verified_origin=True, repro_max_m=0.02)
            self.assertEqual(len(f_hi), 2)
            for r in r_hi:
                self.assertEqual(r["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
