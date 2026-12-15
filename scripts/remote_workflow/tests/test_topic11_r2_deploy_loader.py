"""Topic 11 R2 deploy_loader tests (stdlib only; torch parts skipped when torch is absent)."""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.remote_workflow.edge_benchmark import deploy_loader as dl

ROOT = Path(dl.__file__).resolve().parents[3]
HAS_TORCH = importlib.util.find_spec("torch") is not None


class FakeDType:
    def __init__(self, name: str) -> None:
        self.name = name

    def __str__(self) -> str:
        return self.name


class FakeTensor:
    """Minimal tensor stand-in: .shape/.dtype/.numel()/.element_size()."""

    def __init__(self, shape, dtype="torch.float32", elem=4) -> None:
        self.shape = tuple(shape)
        self.dtype = FakeDType(dtype)
        self._elem = elem

    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n

    def element_size(self) -> int:
        return self._elem


SIG = {"input_shape": [2, 231, 75], "freq_hz": [100.0, 101.5], "pair_index": [[1, 1], [1, 2]]}
GRID = {"tensor": "range_grid_km", "origin": "model_state", "n": 401}


def full_sd() -> dict:
    return {
        "conv.weight": FakeTensor((8, 2, 3, 3)),
        "bn.running_mean": FakeTensor((8,)),
        "bn.num_batches_tracked": FakeTensor((), "torch.int64", 8),
        "head.mem_z": FakeTensor((64, 16)),
        "head.mem_y": FakeTensor((64,)),
        "range_grid_km": FakeTensor((401,)),
        "pending_sum": FakeTensor((16,)),
        "note": "not a tensor",
    }


def manifest(sd=None, label="full", variant="legacy_full", sig=SIG, grid=GRID, **kw) -> dl.TensorManifest:
    return dl.extract_manifest_from_state_dict(sd or full_sd(), label=label, loader_variant=variant, input_signature=sig, grid_source=grid, **kw)


class ManifestTests(unittest.TestCase):
    def test_extract_fields_roles_and_skips_non_tensors(self) -> None:
        m = manifest()
        names = [e.name for e in m.entries]
        self.assertNotIn("note", names)
        e = m.by_name["head.mem_z"]
        self.assertEqual((e.shape, e.dtype, e.nbytes, e.persistent, e.is_prototype, e.role), ((64, 16), "float32", 64 * 16 * 4, True, True, dl.ROLE_PROTOTYPE))
        self.assertEqual(m.by_name["bn.num_batches_tracked"].role, dl.ROLE_TRAINING_COUNTER)
        self.assertEqual(m.by_name["bn.num_batches_tracked"].nbytes, 8)
        self.assertEqual(m.by_name["pending_sum"].role, dl.ROLE_TRAINING_ACCUMULATOR)
        self.assertEqual(m.by_name["range_grid_km"].role, dl.ROLE_GRID)
        self.assertEqual(m.by_name["conv.weight"].role, dl.ROLE_TENSOR)
        self.assertEqual(m.total_bytes, sum(x.nbytes for x in m.entries))
        self.assertEqual(m.prototype_bytes, 64 * 16 * 4 + 64 * 4)
        self.assertIsNone(m.by_name["conv.weight"].sha256)

    def test_non_persistent_buffers_and_roundtrip(self) -> None:
        m = manifest(non_persistent={"freq_window": FakeTensor((75,))})
        self.assertFalse(m.by_name["freq_window"].persistent)
        self.assertEqual(m.persistent_bytes, m.total_bytes - 75 * 4)
        back = dl.TensorManifest.from_dict(json.loads(json.dumps(m.as_dict())))
        self.assertEqual(back.entries, m.entries)
        self.assertEqual(back.input_signature, SIG)

    def test_duplicate_names_rejected(self) -> None:
        e = dl.TensorManifestEntry("a", (1,), "float32", 4)
        with self.assertRaises(ValueError):
            dl.TensorManifest("x", (e, e))

    def test_sha256_without_torch_raises_clear_error(self) -> None:
        with mock.patch.object(dl, "_import_torch", side_effect=dl.TorchUnavailableError("no torch")):
            with self.assertRaises(dl.TorchUnavailableError):
                dl.extract_manifest_from_state_dict(full_sd(), sha256=True)
            with self.assertRaises(dl.TorchUnavailableError):
                dl.export_slim_payload("a.pt", "b.pt", config_row={}, loader_version="v")
        # pure metadata-only comparison still works with torch "missing" when require_sha256=False
        with mock.patch.object(dl, "_import_torch", side_effect=dl.TorchUnavailableError("no torch")):
            self.assertTrue(dl.compare_manifests(manifest(), manifest(label="slim"), require_sha256=False).PASS)

    def test_zero_dim_scalar_tensor_hashing_uses_reshape(self) -> None:
        """Regression test: 0-D scalar tensor must reshape(-1) before .view(torch.uint8)."""
        import hashlib
        import struct

        scalar_bytes = struct.pack("<q", 42)

        class MockUint8Array:
            def __init__(self, raw: bytes) -> None:
                self._raw = raw

            def tobytes(self) -> bytes:
                return self._raw

        class MockTorchTensor:
            def __init__(self, shape: tuple[int, ...], raw: bytes, dtype: str = "torch.int64", elem: int = 8) -> None:
                self.shape = shape
                self._raw = raw
                self.dtype = dtype
                self._elem = elem

            def numel(self) -> int:
                n = 1
                for s in self.shape:
                    n *= s
                return n

            def element_size(self) -> int:
                return self._elem

            def detach(self) -> "MockTorchTensor":
                return self

            def cpu(self) -> "MockTorchTensor":
                return self

            def contiguous(self) -> "MockTorchTensor":
                return self

            def reshape(self, *dims: int) -> "MockTorchTensor":
                assert dims == (-1,)
                return MockTorchTensor((self.numel(),), self._raw, self.dtype, self._elem)

            def view(self, dtype: object) -> "MockTorchTensor":
                if len(self.shape) == 0:
                    raise RuntimeError("self.dim() cannot be 0 to view with different element size")
                return MockTorchTensor((len(self._raw),), self._raw, "torch.uint8", 1)

            def numpy(self) -> MockUint8Array:
                return MockUint8Array(self._raw)

        fake_torch = type("FakeTorch", (), {"uint8": "torch.uint8"})()
        scalar_t = MockTorchTensor((), scalar_bytes)
        with mock.patch.object(dl, "_import_torch", return_value=fake_torch):
            m = dl.extract_manifest_from_state_dict({"bn.num_batches_tracked": scalar_t}, sha256=True)
        e = m.by_name["bn.num_batches_tracked"]
        self.assertEqual(e.shape, ())
        self.assertEqual(e.nbytes, 8)
        self.assertEqual(e.sha256, hashlib.sha256(scalar_bytes).hexdigest())
        # Pure-stdlib BytesTensor 0-D scalar also hashes cleanly without torch
        bt = dl.BytesTensor.from_int64((), [42])
        m_bt = dl.extract_manifest_from_state_dict({"bn.num_batches_tracked": bt}, sha256=True)
        self.assertEqual(m_bt.by_name["bn.num_batches_tracked"].sha256, e.sha256)

    @unittest.skipUnless(HAS_TORCH, "torch not installed")
    def test_real_torch_tensors_and_sha(self) -> None:
        import torch

        sd = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3), "idx": torch.arange(4, dtype=torch.int64)}
        m = dl.extract_manifest_from_state_dict(sd, sha256=True)
        self.assertEqual((m.by_name["w"].shape, m.by_name["w"].dtype, m.by_name["w"].nbytes), ((2, 3), "float32", 24))
        self.assertEqual(m.by_name["idx"].dtype, "int64")
        self.assertEqual(len(m.by_name["w"].sha256), 64)
        m2 = dl.extract_manifest_from_state_dict({k: v.clone() for k, v in sd.items()}, sha256=True)
        self.assertEqual(m.by_name["w"].sha256, m2.by_name["w"].sha256)
        self.assertTrue(dl.compare_manifests(m, m2).PASS)
        sd["w"][0, 0] = 99
        m3 = dl.extract_manifest_from_state_dict(sd, sha256=True)
        self.assertIn(dl.R_SHA, dl.compare_manifests(m, m3).as_dict()["reason_codes"])


class CompareTests(unittest.TestCase):
    def setUp(self) -> None:
        self.full = manifest()

    def _slim(self, mutate=None, sig=SIG, grid=GRID):
        sd = full_sd()
        if mutate:
            mutate(sd)
        return manifest(sd, label="slim", variant="slim_deploy", sig=sig, grid=grid)

    def test_identical_passes(self) -> None:
        rep = dl.compare_manifests(self.full, self._slim(), require_sha256=False)
        self.assertTrue(rep.PASS)
        d = rep.as_dict()
        self.assertTrue(d["PASS"])
        self.assertEqual(d["n_compared"], 7)
        self.assertEqual(d["reason_codes"], [])
        self.assertIn("not_verified_on_real_model", " ".join(d["notes"]))

    def test_missing_and_extra(self) -> None:
        def mut(sd):
            del sd["head.mem_y"]
            sd["extra.weight"] = FakeTensor((3,))

        rep = dl.compare_manifests(self.full, self._slim(mut), require_sha256=False)
        self.assertFalse(rep.PASS)
        self.assertEqual(rep.missing, ["head.mem_y"])
        self.assertEqual(rep.extra, ["extra.weight"])
        self.assertEqual({r["code"] for r in rep.reasons}, {dl.R_MISSING, dl.R_EXTRA})

    def test_shape_dtype_bytes_persistence_prototype(self) -> None:
        def mut(sd):
            sd["conv.weight"] = FakeTensor((8, 2, 3, 4))  # shape (and bytes)
            sd["bn.running_mean"] = FakeTensor((8,), "torch.float16", 2)  # dtype (and bytes)

        rep = dl.compare_manifests(self.full, self._slim(mut), require_sha256=False)
        codes = {r["code"] for r in rep.reasons}
        self.assertEqual(codes, {dl.R_SHAPE, dl.R_DTYPE, dl.R_BYTES})
        self.assertEqual(rep.shape_mismatch[0]["name"], "conv.weight")
        self.assertEqual(rep.dtype_mismatch[0], {"name": "bn.running_mean", "full": "float32", "slim": "float16"})
        # same shape/dtype but different byte count (e.g. wrong element size) -> bytes only
        def mut2(sd):
            sd["conv.weight"] = FakeTensor((8, 2, 3, 3), "torch.float32", 8)

        rep2 = dl.compare_manifests(self.full, self._slim(mut2), require_sha256=False)
        self.assertEqual({r["code"] for r in rep2.reasons}, {dl.R_BYTES})
        # persistence / prototype flags
        slim = self._slim()
        flipped = dl.TensorManifest(
            "slim",
            tuple(
                dl.TensorManifestEntry(e.name, e.shape, e.dtype, e.nbytes, persistent=(e.name != "bn.running_mean"), is_prototype=(not e.is_prototype) if e.name == "head.mem_z" else e.is_prototype, role=e.role)
                for e in slim.entries
            ),
            SIG,
            GRID,
        )
        rep3 = dl.compare_manifests(self.full, flipped, require_sha256=False)
        self.assertEqual({r["code"] for r in rep3.reasons}, {dl.R_PERSIST, dl.R_PROTO})

    def test_input_signature_and_grid_source(self) -> None:
        bad_sig = json.loads(json.dumps(SIG))
        bad_sig["freq_hz"][1] = 101.6
        rep = dl.compare_manifests(self.full, self._slim(sig=bad_sig), require_sha256=False)
        self.assertEqual({r["code"] for r in rep.reasons}, {dl.R_INPUT_SIG})
        self.assertTrue(any("freq_hz" in x for x in rep.input_signature_diff))
        rep2 = dl.compare_manifests(self.full, self._slim(sig=None), require_sha256=False)
        self.assertIn(dl.R_INPUT_SIG, {r["code"] for r in rep2.reasons})
        rep3 = dl.compare_manifests(self.full, self._slim(grid={"tensor": "range_grid_km", "origin": "metadata", "n": 401}), require_sha256=False)
        self.assertEqual({r["code"] for r in rep3.reasons}, {dl.R_GRID})
        self.assertTrue(any("origin" in x for x in rep3.grid_source_diff))
        rep4 = dl.compare_manifests(self.full, self._slim(grid=None), require_sha256=False)
        self.assertEqual({r["code"] for r in rep4.reasons}, {dl.R_GRID})

    def test_sha256_required_by_default_and_asymmetric_rejected(self) -> None:
        a = dl.TensorManifest("a", (dl.TensorManifestEntry("w", (2,), "float32", 8, sha256="a" * 64),))
        a2 = dl.TensorManifest("a2", (dl.TensorManifestEntry("w", (2,), "float32", 8, sha256="a" * 64),))
        b = dl.TensorManifest("b", (dl.TensorManifestEntry("w", (2,), "float32", 8, sha256="b" * 64),))
        c = dl.TensorManifest("c", (dl.TensorManifestEntry("w", (2,), "float32", 8),))
        # Matching digests PASS
        self.assertTrue(dl.compare_manifests(a, a2).PASS)
        # Mismatched digests FAIL
        self.assertEqual({r["code"] for r in dl.compare_manifests(a, b).reasons}, {dl.R_SHA})
        # Asymmetric SHA-256 (missing on either side) MUST FAIL under BOTH require_sha256=True and False!
        self.assertFalse(dl.compare_manifests(a, c).PASS)
        self.assertEqual({r["code"] for r in dl.compare_manifests(a, c).reasons}, {dl.R_SHA})
        self.assertFalse(dl.compare_manifests(c, a).PASS)
        self.assertFalse(dl.compare_manifests(a, c, require_sha256=False).PASS)
        self.assertFalse(dl.compare_manifests(c, a, require_sha256=False).PASS)
        # Missing on both sides FAILS by default (require_sha256=True); passes only if explicitly opted out
        self.assertFalse(dl.compare_manifests(c, c).PASS)
        self.assertEqual({r["code"] for r in dl.compare_manifests(c, c).reasons}, {dl.R_SHA})
        self.assertTrue(dl.compare_manifests(c, c, require_sha256=False).PASS)

    def test_declared_waivers_are_reported_not_hidden(self) -> None:
        def mut(sd):
            del sd["bn.num_batches_tracked"]
            del sd["pending_sum"]

        slim = self._slim(mut)
        self.assertFalse(dl.compare_manifests(self.full, slim, require_sha256=False).PASS)
        rep = dl.compare_manifests(
            self.full,
            slim,
            allowed_missing={"bn.num_batches_tracked": "training counter", "pending_sum": "training accumulator"},
            require_sha256=False,
        )
        self.assertTrue(rep.PASS)
        self.assertEqual({w["name"] for w in rep.waived}, {"bn.num_batches_tracked", "pending_sum"})
        self.assertEqual(rep.waived[0]["reason"] in ("training counter", "training accumulator"), True)
        # a waiver never excuses an undeclared drop
        def mut2(sd):
            del sd["head.mem_z"]

        rep2 = dl.compare_manifests(self.full, self._slim(mut2), allowed_missing=["pending_sum"], require_sha256=False)
        self.assertEqual(rep2.missing, ["head.mem_z"])
        self.assertFalse(rep2.PASS)
        # list form
        rep3 = dl.compare_manifests(self.full, slim, allowed_missing=["bn.num_batches_tracked", "pending_sum"], require_sha256=False)
        self.assertTrue(rep3.PASS)

    def test_illegal_waivers_for_weights_prototypes_grids_and_extra_state_rejected(self) -> None:
        for forbidden in ("conv.weight", "head.mem_z", "range_grid_km", "extra_state"):
            with self.subTest(forbidden=forbidden):
                def mut(sd, target=forbidden):
                    sd.pop(target, None)

                rep = dl.compare_manifests(
                    self.full,
                    self._slim(mut),
                    allowed_missing={forbidden: "attempting forbidden waiver"},
                    require_sha256=False,
                )
                self.assertFalse(rep.PASS)
                self.assertIn(dl.R_ILLEGAL_WAIVER, rep.as_dict()["reason_codes"])
                self.assertEqual(rep.waived, [])

    def test_empty_manifest_fails(self) -> None:
        empty = dl.TensorManifest("e", ())
        rep = dl.compare_manifests(empty, empty)
        self.assertFalse(rep.PASS)
        self.assertEqual({r["code"] for r in rep.reasons}, {dl.R_EMPTY})

    def test_windowed_read_embedded_in_report(self) -> None:
        bad = dl.windowed_read_check([0, 1, 2, 4], True, n_windows=700)
        rep = dl.compare_manifests(self.full, self._slim(), windowed_read=bad, require_sha256=False)
        self.assertFalse(rep.PASS)
        self.assertEqual({r["code"] for r in rep.reasons}, {dl.R_WINDOW})
        good = dl.windowed_read_check(list(range(700)) + [0, 1, 2], True)
        self.assertTrue(dl.compare_manifests(self.full, self._slim(), windowed_read=good, require_sha256=False).PASS)


class WindowedReadTests(unittest.TestCase):
    def test_wrap_to_zero_ok(self) -> None:
        r = dl.windowed_read_check([0, 1, 2, 0, 1], True, n_windows=3)
        self.assertTrue(r["ok"])
        self.assertEqual((r["wrapped_requests"], r["out_of_range_requests"]), (2, 0))

    def test_no_wrap_flags_out_of_range(self) -> None:
        r = dl.windowed_read_check([0, 1, 2, 0], False, n_windows=3)
        self.assertFalse(r["ok"])
        self.assertEqual(r["out_of_range_requests"], 1)
        self.assertEqual(r["first_mismatch"], {"request": 3, "got": 0, "expected": None})

    def test_wrong_wrap_target_or_skip(self) -> None:
        r = dl.windowed_read_check([0, 1, 2, 1], True, n_windows=3)  # wrapped to 1, not 0
        self.assertFalse(r["ok"])
        self.assertEqual(r["first_mismatch"], {"request": 3, "got": 1, "expected": 0})
        self.assertFalse(dl.windowed_read_check([0, 2], True, n_windows=3)["ok"])  # skipped window
        self.assertFalse(dl.windowed_read_check([0, 1, 3], True, n_windows=3)["ok"])  # beyond bound

    def test_default_700_and_digest_comparison(self) -> None:
        self.assertTrue(dl.windowed_read_check(list(range(700)), False)["ok"])
        self.assertFalse(dl.windowed_read_check(list(range(701)), False)["ok"])
        src = [f"d{i}" for i in range(3)]
        ok = dl.windowed_read_check([0, 1, 2, 0], True, n_windows=3, source_digests=src, bounded_digests=["d0", "d1", "d2", "d0"])
        self.assertTrue(ok["ok"])
        self.assertEqual(ok["digests_checked"], 4)
        bad = dl.windowed_read_check([0, 1, 2, 0], True, n_windows=3, source_digests=src, bounded_digests=["d0", "d1", "d2", "dX"])
        self.assertFalse(bad["ok"])
        self.assertTrue(bad["reasons"][0]["detail"]["digest_mismatch"])
        short = dl.windowed_read_check([0, 1], True, n_windows=3, source_digests=src, bounded_digests=["d0"])
        self.assertFalse(short["ok"])


class FileSizeAndGateTests(unittest.TestCase):
    def test_slim_file_size_report_ints_and_paths(self) -> None:
        rep = dl.slim_file_size_report(8 * 1024 * 1024, 2 * 1024 * 1024)
        self.assertEqual((rep["full_file_mib"], rep["slim_file_mib"], rep["slim_over_full_ratio"]), (8.0, 2.0, 0.25))
        self.assertEqual(rep["reduction_bytes"], 6 * 1024 * 1024)
        self.assertTrue(rep["must_not_replace_legacy_number"])
        self.assertEqual(rep["loader_variant_of_slim_number"], "slim_deploy")
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a.pt", Path(td) / "b.pt"
            a.write_bytes(b"x" * 1000)
            b.write_bytes(b"x" * 400)
            m = manifest()
            r2 = dl.slim_file_size_report(a, b, full_manifest=m, slim_manifest=m)
            self.assertEqual((r2["full_file_bytes"], r2["slim_file_bytes"]), (1000, 400))
            self.assertEqual(r2["slim_non_tensor_overhead_bytes"], 400 - m.total_bytes)
        self.assertIsNone(dl.slim_file_size_report(0, 0)["slim_over_full_ratio"])

    def test_required_gates(self) -> None:
        gates = dl.required_equivalence_gates()
        ids = {g["id"] for g in gates}
        for needed in (
            "slim_loader_version_pinned",
            "slim_loader_empty_shell_equivalence",
            "slim_loader_full_700_window_equivalence",
            "bounded_read_wraparound_equivalence",
            "no_pytorch_trt_host_version_pinned",
            "no_pytorch_trt_host_empty_shell_equivalence",
            "no_pytorch_trt_host_full_700_window_equivalence",
            "slim_memory_not_filed_under_legacy",
        ):
            self.assertIn(needed, ids)
        self.assertTrue(all(g["status"] == "not_verified_on_real_model_in_stage2" for g in gates))
        self.assertEqual(dl.gate_names(), tuple(g["id"] for g in gates))
        rep = dl.equivalence_gate_report()
        self.assertFalse(rep["all_closed"])
        self.assertTrue(all(g["status"] == "not_verified" for g in rep["gates"]))
        rep2 = dl.equivalence_gate_report({n: True for n in dl.gate_names()})
        self.assertTrue(rep2["all_closed"])
        rep3 = dl.equivalence_gate_report({"slim_loader_version_pinned": False})
        self.assertEqual(rep3["gates"][0]["status"], "FAIL")
        with self.assertRaises(ValueError):
            dl.equivalence_gate_report({"nonexistent": True})

    def test_export_and_load_slim_payload_roundtrip_and_integrity(self) -> None:
        schema = dl.slim_payload_schema()
        self.assertEqual(schema["format"], dl.SLIM_PAYLOAD_FORMAT)
        self.assertEqual(schema["loader_identity"], dl.SLIM_LOADER_IDENTITY)
        self.assertIn("tensors", schema["keys"])

        legacy_fixture = {
            "model_state": {
                "conv.weight": dl.BytesTensor.from_floats((2, 3), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).as_dict(),
                "bn.running_mean": dl.BytesTensor.from_floats((2,), [0.5, -0.5]).as_dict(),
                "bn.num_batches_tracked": dl.BytesTensor.from_int64((), [100]).as_dict(),
                "head.mem_z": dl.BytesTensor.from_floats((4, 2), [float(i) for i in range(8)]).as_dict(),
                "head.mem_y": dl.BytesTensor.from_floats((4,), [1.0, 2.0, 3.0, 4.0]).as_dict(),
                "head.mem_e": dl.BytesTensor.from_floats((4,), [0.1, 0.2, 0.3, 0.4]).as_dict(),
                "head.mem_str": dl.BytesTensor.from_floats((4, 2), [0.25] * 8).as_dict(),
                "range_grid_km": dl.BytesTensor.from_floats((5,), [1.0, 2.0, 3.0, 4.0, 5.0]).as_dict(),
                "pending_sum": dl.BytesTensor.from_floats((16,), [0.0] * 16).as_dict(),
            },
            "non_persistent": {
                "freq_window": dl.BytesTensor.from_floats((4,), [1.0, 0.5, 0.5, 1.0]).as_dict(),
            },
            "input_signature": SIG,
            "extra_state": {"target_mean_km": 4.5, "target_std_km": 1.2, "prototype_validity": {"valid_count": 4}},
            "optimizer_state": {"blob": "x" * 4096},
            "scheduler_state": {"last_epoch": 120},
            "trainer_state": {"history": [0.1] * 200},
        }
        with tempfile.TemporaryDirectory() as td:
            src_path = Path(td) / "legacy_ckpt.json"
            slim_path = Path(td) / "slim_ckpt.json"
            src_path.write_text(json.dumps(legacy_fixture), encoding="utf-8")

            exported = dl.export_slim_payload(
                src_path,
                slim_path,
                config_row={"config_id": "cpk_Q3_full"},
                loader_version="slim_deploy-v1.0",
            )
            self.assertEqual(exported["loader_identity"], "slim_deploy")
            self.assertTrue(exported["equivalence_report"].PASS)
            self.assertEqual(exported["stripped_checkpoint_keys"], ["optimizer_state", "scheduler_state", "trainer_state"])
            self.assertEqual(exported["stripped_tensors"], ["bn.num_batches_tracked", "pending_sum"])
            self.assertLess(exported["slim_bytes"], exported["legacy_bytes"])
            self.assertEqual(exported["size_report"]["legacy_bytes"], exported["legacy_bytes"])
            self.assertEqual(exported["size_report"]["slim_bytes"], exported["slim_bytes"])
            self.assertTrue(slim_path.is_file())

            # Load back and cryptographically verify every tensor + input_signature + prototypes + grid
            loaded = dl.load_slim_payload(slim_path, verify_sha256=True, expected_input_signature=SIG)
            self.assertEqual(loaded["loader_identity"], "slim_deploy")
            self.assertEqual(loaded["loader_version"], "slim_deploy-v1.0")
            self.assertTrue(loaded["sha256_verified"])
            self.assertEqual(set(loaded["prototypes"]), {"head.mem_z", "head.mem_y", "head.mem_e", "head.mem_str"})
            self.assertEqual(loaded["extra_state"]["target_mean_km"], 4.5)
            self.assertEqual(loaded["scalars"]["target_std_km"], 1.2)
            self.assertEqual(loaded["prototype_validity"], {"valid_count": 4})
            self.assertEqual(loaded["grid_source"]["tensor"], "range_grid_km")
            self.assertEqual(loaded["grid_source"]["origin"], "model_state")
            self.assertEqual(len(loaded["grid_source"]["sha256"]), 64)
            self.assertNotIn("bn.num_batches_tracked", loaded["tensors"])
            self.assertNotIn("pending_sum", loaded["tensors"])
            self.assertIn("freq_window", loaded["non_persistent"])

            # Input signature mismatch rejected
            bad_sig = dict(SIG, freq_hz=[999.0])
            with self.assertRaises(dl.DeployLoaderError) as ctx_sig:
                dl.load_slim_payload(slim_path, expected_input_signature=bad_sig)
            self.assertIn(dl.R_INPUT_SIG, str(ctx_sig.exception))

            # Tampering with tensor bytes fails SHA-256 verification on load
            tampered = json.loads(slim_path.read_text(encoding="utf-8"))
            tampered["tensors"]["conv.weight"] = dl.BytesTensor.from_floats((2, 3), [9.0, 2.0, 3.0, 4.0, 5.0, 6.0]).as_dict()
            tampered_path = Path(td) / "tampered.json"
            tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(dl.DeployLoaderError) as ctx_sha:
                dl.load_slim_payload(tampered_path, verify_sha256=True)
            self.assertIn(dl.R_SHA, str(ctx_sha.exception))

            # Illegal waiver during export is rejected before writing output
            bad_out = Path(td) / "should_not_exist.json"
            with self.assertRaises(dl.DeployLoaderError) as ctx_w:
                dl.export_slim_payload(src_path, bad_out, allowed_missing=["head.mem_z"], loader_version="v1")
            self.assertIn(dl.R_ILLEGAL_WAIVER, str(ctx_w.exception))
            self.assertFalse(bad_out.exists())

    def test_verify_numerical_equivalence_700_window_gating(self) -> None:
        leg = [1.0 + i * 0.01 for i in range(700)]
        slm_ok = [v + 1e-6 for v in leg]
        wr_ok = dl.windowed_read_check(list(range(700)) + [0, 1], True)
        ok = dl.verify_numerical_equivalence(leg, slm_ok, max_abs_diff_tol=1e-5, expected_windows=700, wraparound_checked=True, windowed_read=wr_ok)
        self.assertTrue(ok["PASS"])
        self.assertLessEqual(ok["max_abs_diff"], 1e-5)
        self.assertEqual(ok["n_exceeding_tol"], 0)

        # Single window exceeds tolerance => FAIL
        slm_bad = list(leg)
        slm_bad[350] += 5e-4
        bad_diff = dl.verify_numerical_equivalence(leg, slm_bad, max_abs_diff_tol=1e-5)
        self.assertFalse(bad_diff["PASS"])
        self.assertIn(dl.R_NUMERICAL_DIFF, bad_diff["reason_codes"])
        self.assertEqual(bad_diff["worst_window_idx"], 350)

        # Missing wraparound check => FAIL
        no_wrap = dl.verify_numerical_equivalence(leg, slm_ok, wraparound_checked=False)
        self.assertFalse(no_wrap["PASS"])
        self.assertIn(dl.R_NUMERICAL_WRAP, no_wrap["reason_codes"])

        # Wrong window count => FAIL
        short = dl.verify_numerical_equivalence(leg[:699], slm_ok[:699])
        self.assertFalse(short["PASS"])
        self.assertIn(dl.R_NUMERICAL_LEN, short["reason_codes"])

        # Non-finite prediction => FAIL
        slm_nan = list(leg)
        slm_nan[12] = float("nan")
        nan_rep = dl.verify_numerical_equivalence(leg, slm_nan)
        self.assertFalse(nan_rep["PASS"])
        self.assertIn(dl.R_NUMERICAL_NONFINITE, nan_rep["reason_codes"])


class R1AuditTests(unittest.TestCase):
    """The documented R1 loader facts must be anchored in the real R1 source (code, not guesses)."""

    @staticmethod
    def _norm(text: str) -> str:
        return " ".join(text.split())

    def test_every_fact_anchor_exists_in_r1_source(self) -> None:
        cache: dict[str, str] = {}
        for fact in dl.R1_LOADER_FACTS:
            self.assertTrue(fact["anchors"], fact["id"])
            for rel, snippet in fact["anchors"]:
                if rel not in cache:
                    p = ROOT / rel
                    self.assertTrue(p.is_file(), rel)
                    cache[rel] = self._norm(p.read_text(encoding="utf-8"))
                self.assertIn(self._norm(snippet), cache[rel], f"{fact['id']}: {snippet!r} not found in {rel}")

    def test_docs_constant_states_load_behaviour_and_status(self) -> None:
        self.assertIs(dl.docs, dl.LOADER_DOCS)
        text = dl.LOADER_DOCS
        for ident in ("F1_full_file_sha256", "F4_raw_checkpoint_retained", "F6_trt_path_extra_loads", "F8_static_resource_double_load"):
            self.assertIn(ident, text)
        self.assertIn("not_verified_on_real_model", text)
        self.assertIn("mem_z/mem_y/mem_e/mem_str", text)
        mod_doc = dl.__doc__
        self.assertIn("torch.load(path, map_location=\"cpu\", weights_only=False)", mod_doc)
        self.assertIn("raw_checkpoint=raw", mod_doc)
        self.assertIn("two loads in one process", mod_doc)

    def test_r1_double_load_in_static_resource_worker_is_real(self) -> None:
        """Counter-example first: the R1 resource worker really contains two load sites in one function."""
        src = (ROOT / "scripts/remote_workflow/edge_benchmark/jetson_runner.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_worker_static_resource")
        calls = [n.func.id for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        self.assertEqual(calls.count("load_frozen_asset"), 1)
        self.assertEqual(calls.count("_load_config_runner"), 1)
        # _load_config_runner itself loads (again) via load_frozen_asset
        lcr = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_load_config_runner")
        inner = [n.func.id for n in ast.walk(lcr) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        self.assertEqual(inner.count("load_frozen_asset"), 2)  # TRT-discrete grid read + regular path


class StaticGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = Path(dl.__file__).read_text(encoding="utf-8")
        self.tree = ast.parse(self.source, feature_version=(3, 10))

    def test_torch_only_lazily_inside_functions(self) -> None:
        allowed_top = set(sys.stdlib_module_names)
        top_level_imports = [n for n in self.tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        for node in top_level_imports:
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                self.assertIn(m.split(".")[0], allowed_top, m)
        # any import of torch occurs inside a function body
        torch_imports = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "torch" for a in node.names):
                torch_imports.append(node)
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "torch":
                torch_imports.append(node)
        func_nodes = [n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)]
        for imp in torch_imports:
            self.assertTrue(any(imp in ast.walk(f) for f in func_nodes), "torch imported at module level")
        for bad in ("numpy", "scipy", "h5py"):
            self.assertNotIn(f"import {bad}", self.source)

    def test_no_311_plus_and_no_scheduler_imports(self) -> None:
        for bad in ("file_digest", "tomllib", "trapezoid", "datetime.UTC", "ExceptionGroup"):
            self.assertNotIn(bad, self.source)
        for forbidden in ("edge_plan", "edge_dispatch", "jetson_runner", "export_wrappers"):
            for node in ast.walk(self.tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(forbidden, node.module or "")
                if isinstance(node, ast.Import):
                    self.assertFalse(any(forbidden in a.name for a in node.names))


if __name__ == "__main__":
    unittest.main()
