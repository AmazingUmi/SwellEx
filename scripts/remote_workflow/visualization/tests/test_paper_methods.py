import hashlib
from pathlib import Path
import struct
import tempfile
import unittest

from scripts.remote_workflow.metrics_contract import PredictionRow
from scripts.remote_workflow.visualization.paper_methods import (
    MODELS, SEEDS, Slot, _q_figure, _q_keys, _reference_q_rows, _slot, summarize_q,
)


def make_slot(protocol, model, seed, *, label=2.5, prepared="prepared", source=None, code="code", uv="uv"):
    number = int(protocol[1])
    value = number + (seed - SEEDS[0])
    if source is None and model != "ACA_Author":
        source = model
    return Slot("nativeq-target", protocol, model, seed, "S5",
                {"prepared": prepared, "warm_start": source, "code_sha256": code, "uv_lock_sha256": uv},
                {"mae_km": value, "rmse_km": value + 1},
                [PredictionRow(0, number, number + .5, 2.25, label)])


class CompleteMethodsReportTest(unittest.TestCase):
    def test_equal_protocol_weight_within_seed_and_sample_sd(self):
        slots = [make_slot(*key) for key in reversed(_q_keys())]
        by_key, summary = summarize_q(slots)
        self.assertEqual(len(by_key), 36)
        self.assertEqual(len(summary), 6)
        self.assertEqual(summary[0], {"model": MODELS[0], "metric": "mae_km", "n_seeds": 3,
                                      "seed_2026": 2.5, "seed_2027": 3.5, "seed_2028": 4.5,
                                      "mean_km": 3.5, "sample_sd_km": 1.0})
        self.assertEqual(summarize_q(slots[:-1])[1], [])

    def test_rejects_duplicate_or_changed_label_data_and_source(self):
        model = "LD_Paper"
        base = make_slot("Q1", model, 2026)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_q([base, base])
        for other in (
            make_slot("Q1", model, 2027, label=2.51),
            make_slot("Q1", model, 2027, prepared="other"),
            make_slot("Q2", model, 2027, source="other"),
        ):
            with self.subTest(slot=other), self.assertRaisesRegex(ValueError, "disagree"):
                summarize_q([base, other])

    def test_q_matrix_rejects_mixed_executable_or_frozen_environment(self):
        base = make_slot("Q1", "ACA_Author", 2026)
        for other in (make_slot("Q2", "ACA_Author", 2026, code="other"),
                      make_slot("Q2", "ACA_Author", 2026, uv="other")):
            with self.subTest(slot=other), self.assertRaisesRegex(ValueError, "code or frozen environment"):
                summarize_q([base, other])

    def test_q_reference_hdf5_independent_label_digest_and_cache(self):
        import h5py
        from scripts.remote_workflow.paper_study import sha256_file

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            path = base / "Q1/LD_Paper/heldout.h5"
            path.parent.mkdir(parents=True)
            with h5py.File(path, "w") as h5:
                h5["split/source_segment_idx"] = [[42]]
                h5["time/window_center_s"] = [[1.5]]
                h5["y_range_km"] = [[2.5]]
            prepared = {"manifest": {"path": str(base / "manifest.json"), "sha256": "prepared"}}
            record = {"path": str(path), "sha256": sha256_file(path)}
            proof = {"legacy_source_segment_idx": [42], "window_center_s": [1.5],
                     "label_float32_sha256": hashlib.sha256(struct.pack("<f", 2.5)).hexdigest()}
            partition = {"models": {"LD_Paper": {"heldout": record}}, "partitions": {"heldout": proof}}
            cache = {}
            self.assertEqual(_reference_q_rows(prepared, "Q1", partition, 1, cache), ([(42, 1.5, 2.5)], record))
            self.assertEqual(len(cache), 1)
            proof["label_float32_sha256"] = "bad"
            with self.assertRaisesRegex(ValueError, "labels do not match"):
                _reference_q_rows(prepared, "Q1", partition, 1, {})
            with path.open("ab") as f:
                f.write(b"invalid")
            with self.assertRaisesRegex(ValueError, "HDF5 identity mismatch"):
                _reference_q_rows(prepared, "Q1", partition, 1, {})

    def test_csv_metrics_are_recomputed(self):
        from scripts.remote_workflow.paper_study import sha256_file

        with tempfile.TemporaryDirectory() as tmp:
            csv = Path(tmp) / "prediction.csv"
            csv.write_text("sample,source_segment_idx,window_center_s,pred_range_km,true_range_km,abs_error_km\n"
                           "0,42,1.5,4.0,2.0,2.0\n")
            args = dict(study="ld2022", role="S5", protocol="native", model="LD_Paper", seed=2026,
                        identity={}, record={"sha256": sha256_file(csv)}, count=1)
            self.assertEqual(_slot(csv, expected=[{"samples": 1, "mae_km": 2, "rmse_km": 2}], **args).metrics,
                             {"samples": 1, "mae_km": 2, "rmse_km": 2})
            with self.assertRaisesRegex(ValueError, "reproduce"):
                _slot(csv, expected=[{"samples": 1, "mae_km": 2, "rmse_km": 1}], **args)
            with self.assertRaisesRegex(ValueError, "test dataset"):
                _slot(csv, expected=[{"samples": 1, "mae_km": 2, "rmse_km": 2}],
                      expected_rows=[(42, 1.5, 2.01)], **args)
            csv.write_text(csv.read_text().replace("42", "43"))
            with self.assertRaisesRegex(ValueError, "digest"):
                _slot(csv, expected=[{"samples": 1, "mae_km": 2, "rmse_km": 2}], **args)

    def test_plot_incomplete_slots_and_zero_based_axis(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        slots, summary = summarize_q([make_slot("Q1", "ACA_Author", seed) for seed in SEEDS])
        self.assertEqual(summary, [])
        fig, _ = _q_figure(plt, slots, "mae_km")
        try:
            fig.canvas.draw()
            self.assertTrue(all(ax.get_ylim()[0] == 0 for ax in fig.axes))
            self.assertGreater(fig.axes[0].get_ylim()[1], 3)
            self.assertEqual(sum(text.get_text() == "Missing" for ax in fig.axes for text in ax.texts), 11)
        finally:
            plt.close(fig)
