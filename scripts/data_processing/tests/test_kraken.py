"""Independent SHD byte fixtures and isolated runner contracts; run on haiqin."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.data_processing.kraken import (
    ShdFormatError, _flp_axes, read_shd, run_kraken_field, sha256_file,
)


def write_fixture(path: Path, endian: str = "<", plot_type: bytes = b"rectilin  ") -> np.ndarray:
    """Direct-access byte oracle, independently laid out from RWSHDFile.f90.

    Two frequencies, two source depths, three receivers, four ranges deliberately
    exercise every index. Unequal real/imaginary values detect swaps/conjugation.
    """
    stride = 164
    rows = []
    payloads = [
        struct.pack(endian + "i80s", stride // 4, b"independent SHD fixture"),
        plot_type,
        struct.pack(endian + "7i2d", 2, 1, 1, 1, 2, 3, 4, 49.0, 0.0),
        struct.pack(endian + "2d", 49.0, 64.0),
        struct.pack(endian + "d", 0.0), struct.pack(endian + "d", 0.0),
        struct.pack(endian + "d", 0.0), struct.pack(endian + "2f", 5.0, 10.0),
        struct.pack(endian + "3f", 94.125, 100.0, 212.25),
        struct.pack(endian + "4d", 1000.0, 2000.0, 3000.0, 4000.0),
    ]
    for f in range(2):
        for s in range(2):
            for z in range(3):
                values = []
                row = []
                for r in range(4):
                    re = 1000 * f + 100 * s + 10 * z + r + 0.25
                    im = -re - 0.5
                    values.extend((re, im))
                    row.append(complex(re, im))
                rows.append(row)
                payloads.append(struct.pack(endian + "8f", *values))
    path.write_bytes(b"".join(payload.ljust(stride, b"\x00") for payload in payloads))
    return np.asarray(rows, dtype=np.complex64).reshape(2, 2, 3, 4)


FLP = """'isolated test'
'RAO'
9999
1
0.0 /
4
1 4 /
2
5 10 /
3
94.125 100 212.25
3
0 /
"""


class ShdReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / "input.shd"

    def tearDown(self):
        self.temp.cleanup()

    def test_all_frequency_depth_range_samples_in_both_byte_orders(self):
        for endian, label in (("<", "little"), (">", "big")):
            with self.subTest(endian=endian):
                expected = write_fixture(self.path, endian)
                actual = read_shd(self.path)
                np.testing.assert_array_equal(actual.pressure, expected)
                np.testing.assert_array_equal(actual.frequencies_hz, [49, 64])
                np.testing.assert_array_equal(actual.source_depths_m, [5, 10])
                np.testing.assert_array_equal(actual.receiver_depths_m, [94.125, 100, 212.25])
                np.testing.assert_array_equal(actual.ranges_m, [1000, 2000, 3000, 4000])
                self.assertEqual(actual.byte_order, label)
                self.assertEqual(actual.pressure.dtype, np.dtype("complex64"))
                self.assertEqual(actual.summary()["axis_order"], ["frequency", "source_depth", "receiver_depth", "range"])

    def test_blank_field_marker_requires_explicit_known_producer(self):
        write_fixture(self.path, plot_type=b"          ")
        with self.assertRaisesRegex(ShdFormatError, "PlotType"):
            read_shd(self.path)
        self.assertEqual(read_shd(self.path, allow_field_blank_plot_type=True).pressure.shape, (2, 2, 3, 4))

    def test_unsupported_layouts_fail_even_with_blank_marker_permission(self):
        for marker in (b"irregular ", b"TL        ", b"unknown   "):
            write_fixture(self.path, plot_type=marker)
            with self.subTest(marker=marker), self.assertRaisesRegex(ShdFormatError, "PlotType"):
                read_shd(self.path, allow_field_blank_plot_type=True)

    def _mutate(self, offset: int, payload: bytes):
        with self.path.open("r+b") as handle:
            handle.seek(offset)
            handle.write(payload)

    def test_extra_spatial_dimensions_cannot_be_silently_dropped(self):
        for dimension in (1, 2, 3):
            write_fixture(self.path)
            self._mutate(2 * 164 + 4 * dimension, struct.pack("<i", 2))
            with self.assertRaisesRegex(ShdFormatError, "singleton"):
                read_shd(self.path)

    def test_malformed_and_truncated_files_are_rejected(self):
        for length in (0, 3, 84, 10 * 164, 22 * 164 - 1, 21 * 164):
            write_fixture(self.path)
            data = self.path.read_bytes()
            self.path.write_bytes(data[:length])
            with self.subTest(length=length), self.assertRaises(ShdFormatError):
                read_shd(self.path)
        write_fixture(self.path)
        with self.path.open("ab") as handle:
            handle.write(bytes(164))
        with self.assertRaisesRegex(ShdFormatError, "size"):
            read_shd(self.path)

    def test_invalid_record_length_dimension_and_allocation_limit(self):
        write_fixture(self.path)
        self._mutate(0, struct.pack("<i", -1))
        with self.assertRaises(ShdFormatError):
            read_shd(self.path)
        write_fixture(self.path)
        self._mutate(2 * 164, struct.pack("<i", 0))
        with self.assertRaisesRegex(ShdFormatError, "positive"):
            read_shd(self.path)
        write_fixture(self.path)
        with self.assertRaisesRegex(ShdFormatError, "allocation"):
            read_shd(self.path, max_pressure_values=47)
        with self.assertRaises(ValueError):
            read_shd(self.path, max_pressure_values=True)

    def test_nonfinite_or_invalid_axes_and_complex_samples(self):
        cases = [
            (3 * 164, struct.pack("<d", float("nan"))),
            (3 * 164, struct.pack("<d", -49.0)),
            (3 * 164 + 8, struct.pack("<d", 49.0)),
            (7 * 164, struct.pack("<f", -5.0)),
            (10 * 164 + 4, struct.pack("<f", float("inf"))),
        ]
        for offset, value in cases:
            write_fixture(self.path)
            self._mutate(offset, value)
            with self.subTest(offset=offset), self.assertRaises(ShdFormatError):
                read_shd(self.path)

    def test_axis_record_must_fit_declared_stride(self):
        # Nrr=21 makes its double vector exceed 164 bytes; provide matching rows
        # so the boundary check cannot be masked by a file-size rejection.
        write_fixture(self.path)
        self._mutate(2 * 164 + 24, struct.pack("<i", 21))
        with self.assertRaisesRegex(ShdFormatError, "exceeds"):
            read_shd(self.path)


class KrakenRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = self.root / "original.env"
        self.env.write_bytes(b"original environment bytes\r\n")
        self.flp = self.root / "original.flp"
        self.flp.write_text(FLP)
        self.source = self.root / "source.json"
        self.source.write_text(json.dumps({"schema": "kraken-source-v1", "origin": "/provided/source",
                                          "files": [{"path": "Kraken/kraken.f90", "sha256": "1" * 64}]}))
        binaries = {}
        for role in ("kraken", "field"):
            path = self.root / (role + ".exe")
            path.write_bytes(("fake-" + role).encode())
            path.chmod(0o700)
            binaries[role] = {"path": str(path), "sha256": sha256_file(path)}
        self.build = self.root / "build.json"
        self.build.write_text(json.dumps({"schema": "kraken-build-v1", "solver_identity": "KRAKEN",
                                         "source_manifest": {"path": str(self.source), "sha256": sha256_file(self.source)},
                                         "compiler": {"command": "gfortran", "version": "test fixture", "flags": "-O2"},
                                         "binaries": binaries}))
        self.kwargs = dict(env_path=self.env, flp_path=self.flp, output_dir=self.root / "new-run",
                           build_manifest=self.build, build_manifest_sha256=sha256_file(self.build),
                           expected_frequencies_hz=[49.0, 64.0])

    def tearDown(self):
        self.temp.cleanup()

    def fake_run(self, command, **kwargs):
        cwd = kwargs["cwd"]
        self.assertEqual(cwd, self.root / "new-run")
        self.assertEqual(command[1:], ["case"])
        self.assertEqual(Path(command[0]).parent, cwd / "tools")
        self.assertEqual((cwd / "case.env").read_bytes(), self.env.read_bytes())
        if command[0].endswith("kraken.exe"):
            (cwd / "case.mod").write_bytes(b"synthetic modes")
        else:
            write_fixture(cwd / "case.shd", plot_type=b"          ")
            (cwd / "field.prt").write_text("Field completed successfully\n")
        return subprocess.CompletedProcess(command, 0)

    def test_run_snapshots_inputs_and_tools_and_records_all_outputs(self):
        before = {path: path.read_bytes() for path in (self.env, self.flp, self.build, self.source)}
        with patch("scripts.data_processing.kraken.subprocess.run", side_effect=self.fake_run) as calls:
            field = run_kraken_field(**self.kwargs)
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(field.pressure.shape, (2, 2, 3, 4))
        for path, data in before.items():
            self.assertEqual(path.read_bytes(), data)
        report = json.loads((self.kwargs["output_dir"] / "provenance.json").read_text())
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["pack"], "base_pack")
        self.assertEqual(report["expected_frequencies_hz"], [49.0, 64.0])
        self.assertIn("case.shd", report["outputs"])
        self.assertIn("tools/field.exe", report["outputs"])
        self.assertEqual(report["inputs"]["case.env"]["sha256"], sha256_file(self.env))
        previous = (self.kwargs["output_dir"] / "case.shd").read_bytes()
        with self.assertRaises(FileExistsError):
            run_kraken_field(**self.kwargs)
        self.assertEqual((self.kwargs["output_dir"] / "case.shd").read_bytes(), previous)

    def test_tampered_binary_manifest_or_source_refused_before_output_creation(self):
        for target in (self.build, self.source, self.root / "kraken.exe", self.root / "field.exe"):
            old = target.read_bytes()
            target.write_bytes(old + b"modified")
            with self.subTest(target=target), self.assertRaises(ValueError):
                run_kraken_field(**self.kwargs)
            self.assertFalse(self.kwargs["output_dir"].exists())
            target.write_bytes(old)

    def test_failed_solver_retains_failure_report_and_logs(self):
        with patch("scripts.data_processing.kraken.subprocess.run", return_value=subprocess.CompletedProcess([], 7)):
            with self.assertRaisesRegex(RuntimeError, "exit code 7"):
                run_kraken_field(**self.kwargs)
        report = json.loads((self.kwargs["output_dir"] / "provenance.json").read_text())
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(len(report["commands"]), 1)
        self.assertTrue((self.kwargs["output_dir"] / "kraken.stderr.log").exists())

    def test_fortran_zero_exit_without_artifact_is_failure(self):
        with patch("scripts.data_processing.kraken.subprocess.run", return_value=subprocess.CompletedProcess([], 0)):
            with self.assertRaisesRegex(RuntimeError, "nonempty mode"):
                run_kraken_field(**self.kwargs)

    def test_field_requires_success_marker_even_with_valid_pressure(self):
        def no_marker(command, **kwargs):
            result = self.fake_run(command, **kwargs)
            marker = kwargs["cwd"] / "field.prt"
            if marker.exists():
                marker.write_text("ERROR: stopped\n")
            return result
        with patch("scripts.data_processing.kraken.subprocess.run", side_effect=no_marker):
            with self.assertRaisesRegex(RuntimeError, "completion marker"):
                run_kraken_field(**self.kwargs)

    def test_wrong_output_coordinates_are_not_silently_accepted(self):
        def wrong_grid(command, **kwargs):
            result = self.fake_run(command, **kwargs)
            output = kwargs["cwd"] / "case.shd"
            if output.exists():
                with output.open("r+b") as handle:
                    handle.seek(9 * 164)
                    handle.write(struct.pack("<d", 1001.0))
            return result
        with patch("scripts.data_processing.kraken.subprocess.run", side_effect=wrong_grid):
            with self.assertRaisesRegex(ValueError, "requested FLP"):
                run_kraken_field(**self.kwargs)

    def test_wrong_and_reordered_frequency_outputs_are_rejected(self):
        for actual in ((49.0, 65.0), (64.0, 49.0)):
            # Each attempted run owns a fresh directory; neither failed evidence
            # nor the original synthetic input is reused as an output artifact.
            self.kwargs["output_dir"] = self.root / ("frequency-" + str(actual[0]) + "-" + str(actual[1]))
            def wrong_frequencies(command, **kwargs):
                cwd = kwargs["cwd"]
                if command[0].endswith("kraken.exe"):
                    (cwd / "case.mod").write_bytes(b"synthetic modes")
                else:
                    write_fixture(cwd / "case.shd", plot_type=b"          ")
                    (cwd / "field.prt").write_text("Field completed successfully\n")
                    with (cwd / "case.shd").open("r+b") as handle:
                        handle.seek(3 * 164)
                        handle.write(struct.pack("<2d", *actual))
                return subprocess.CompletedProcess(command, 0)
            with self.subTest(actual=actual), patch("scripts.data_processing.kraken.subprocess.run", side_effect=wrong_frequencies):
                with self.assertRaisesRegex(ValueError, "frequency axis"):
                    run_kraken_field(**self.kwargs)
            report = json.loads((self.kwargs["output_dir"] / "provenance.json").read_text())
            self.assertEqual(report["status"], "FAIL")

    def test_frequency_expectation_is_required_and_validated_before_running(self):
        missing = {key: value for key, value in self.kwargs.items() if key != "expected_frequencies_hz"}
        with self.assertRaises(TypeError):
            run_kraken_field(**missing)
        for invalid in ([], [49, 49], [0], [-1], [float("nan")], [[49, 64]], None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                run_kraken_field(**{**self.kwargs, "expected_frequencies_hz": invalid})
            self.assertFalse(self.kwargs["output_dir"].exists())

    def test_timeout_is_recorded_without_retry(self):
        with patch("scripts.data_processing.kraken.subprocess.run", side_effect=subprocess.TimeoutExpired("kraken", 1)) as calls:
            with self.assertRaises(subprocess.TimeoutExpired):
                run_kraken_field(**self.kwargs, timeout_s=1)
        self.assertEqual(calls.call_count, 1)
        report = json.loads((self.kwargs["output_dir"] / "provenance.json").read_text())
        self.assertEqual(report["status"], "FAIL")
        self.assertIn("TimeoutExpired", report["error"])

    def test_reject_incoherent_tilt_and_multiple_profile_inputs(self):
        variants = [FLP.replace("'RAO'", "'RAOI'"), FLP.replace("0 /\n", "1 /\n"),
                    FLP.replace("1\n0.0 /", "2\n0 1 /")]
        for text in variants:
            self.flp.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                run_kraken_field(**self.kwargs)
            self.assertFalse(self.kwargs["output_dir"].exists())

    def test_flp_vector_units_and_depths(self):
        axes = _flp_axes(self.flp)
        np.testing.assert_array_equal(axes["ranges_m"], [1000, 2000, 3000, 4000])
        np.testing.assert_array_equal(axes["source_depths_m"], [5, 10])
        np.testing.assert_array_equal(axes["receiver_depths_m"], [94.125, 100, 212.25])


if __name__ == "__main__":
    unittest.main()
