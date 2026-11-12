"""Selected-run worker contracts; execute on haiqin with mocked numerical work."""
from __future__ import annotations

from contextlib import ExitStack
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

WORKFLOW = Path(__file__).resolve().parents[1]
PROJECT = WORKFLOW.parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.remote_workflow import config, model_plan as tasks, worker

RUN_ID = "20261008T120000Z-01234567"


class SelectedWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="swellex-selected-worker-")
        self.addCleanup(self.temporary.cleanup)
        self.workspace = Path(self.temporary.name).resolve() / "workspace"
        self.run = self.workspace / "runs" / RUN_ID
        self.project = self.run / "project"
        self.project.mkdir(parents=True)
        self.config = copy.deepcopy(config.load_config(WORKFLOW / "presets" / "full.toml"))
        self.config["remote"].update(workspace=str(self.workspace), repository=str(Path(self.temporary.name) / "source"))
        lock = self.project / "uv.lock"
        lock.write_text("frozen dependency fixture\n")
        self.lock_hash = worker.file_hash(lock)
        files = [{"path": "uv.lock", "size": lock.stat().st_size, "sha256": self.lock_hash}]
        self.manifest = {
            "pack": "base_pack", "run_id": RUN_ID, "suite": "selected", "git_head": "fixture", "files": files,
            "source_sha256": hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "config_sha256": hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest(),
        }
        self.request = {"schema_version": 1, "pack": "base_pack", "run_id": RUN_ID, "suite": "selected", "config": self.config, "use_cache": True}
        self.generation = config.generation_payload(self.config)
        self.select("SCM", "ResNet18")

    def select(self, method=None, architecture=None, *, suite="selected", selection_override=None):
        self.request["suite"] = self.manifest["suite"] = suite
        self.request.pop("selection", None)
        self.manifest.pop("selection", None)
        if suite == "selected":
            selection = (
                copy.deepcopy(selection_override)
                if selection_override is not None
                else {"method": method, "network": architecture}
            )
            self.request["selection"] = selection
            self.manifest["selection"] = copy.deepcopy(selection)
        plan = tasks.model_plan(suite, self.request.get("selection"))
        self.generation = config.generation_payload(
            self.config,
            methods=config.generation_methods(self.config, plan),
        )
        self.manifest["config_sha256"] = hashlib.sha256(
            json.dumps(self.config, sort_keys=True).encode()
        ).hexdigest()
        from scripts.remote_workflow.run_identity import make_run_id
        run_id = make_run_id("base_pack", self.config, self.request.get("selection"))
        destination = self.run.with_name(run_id)
        self.run.rename(destination)
        self.run = destination
        self.project = destination / "project"
        self.request["run_id"] = self.manifest["run_id"] = run_id
        self.write_inputs()

    def write_inputs(self):
        for name, value in (("request.json", self.request), ("manifest.json", self.manifest), ("generation_config.json", self.generation)):
            worker.write_json(self.run / name, value)

    def prefix(self):
        return mock.patch.object(sys, "prefix", str(worker.workspace_environment(self.config, self.lock_hash)))

    def instance(self):
        return worker.Worker(self.run)

    def execute_mocked(self, instance, *, environment_failure=False):
        def datasets():
            instance.dataset_dirs = {method: str(self.project / "outputs/Datasets" / method) for method in ("RBD", "SCM")}
            instance.phase("data_generation", lambda: {"status": "PASS"})
            instance.phase("dataset_contract", lambda: {"status": "PASS"})

        def metric(method, model):
            return {"method": method, "model": model, "source_segment_indices": [5, 10]}

        with ExitStack() as stack:
            stack.enter_context(self.prefix())
            environment = stack.enter_context(mock.patch.object(instance, "environment", side_effect=RuntimeError("GPU unavailable") if environment_failure else None, return_value={"cuda_available": True}))
            quick = stack.enter_context(mock.patch.object(instance, "json_command", return_value={"status": "PASS"}))
            identity = stack.enter_context(mock.patch.object(instance, "data_identity", return_value={"inputs": 24}))
            stack.enter_context(mock.patch.object(instance, "datasets", side_effect=datasets))
            neural = stack.enter_context(mock.patch.object(instance, "train_predict", side_effect=metric))
            grnn = stack.enter_context(mock.patch.object(instance, "grnn", side_effect=lambda method: metric(method, tasks.resolve_selection(method, "GRNN")["model"])))
            mfp = stack.enter_context(mock.patch.object(instance, "mfp", side_effect=lambda method, arch: metric(method, tasks.resolve_selection(method, arch)["model"])))
            resume = stack.enter_context(mock.patch.object(instance, "checkpoint_resume"))
            visualization = stack.enter_context(mock.patch.object(instance, "visualize", return_value={"status": "PASS"}))
            code = instance.execute()
        return code, {"environment": environment, "quick": quick, "identity": identity, "neural": neural, "grnn": grnn, "mfp": mfp, "resume": resume, "visualization": visualization}

    def test_selected_neural_execute_runs_exactly_requested_model(self):
        instance = self.instance()
        code, calls = self.execute_mocked(instance)
        self.assertEqual(code, 0)
        calls["neural"].assert_called_once_with("SCM", "scm_resnet18_range")
        calls["grnn"].assert_not_called()
        calls["mfp"].assert_not_called()
        calls["resume"].assert_not_called()
        calls["quick"].assert_not_called()
        calls["identity"].assert_called_once()
        calls["visualization"].assert_called_once()
        self.assertEqual(instance.report["selection"], self.request["selection"])
        self.assertEqual(instance.report["model_plan"], tasks.model_plan("selected", self.request["selection"]))
        self.assertEqual(instance.report["suite"], "selected")
        self.assertEqual(instance.report["purpose"], "configured_model_selection_without_accuracy_acceptance_threshold")
        self.assertEqual(instance.report["not_run"], [])
        self.assertEqual(json.loads((self.run / "reports/metrics.json").read_text())["metrics"][0]["model"], "scm_resnet18_range")
        self.assertEqual(json.loads((self.run / "export/data/report.json").read_text())["status"], "PASS")

    def test_selected_grnn_execute_has_no_neural_training_or_resume(self):
        for method in tasks.METHODS:
            with self.subTest(method=method):
                self.select(method, "GRNN")
                instance = self.instance()
                code, calls = self.execute_mocked(instance)
                self.assertEqual(code, 0)
                calls["grnn"].assert_called_once_with(method)
                for name in ("neural", "mfp", "resume", "quick"):
                    calls[name].assert_not_called()
                phases = {row["name"] for row in instance.report["checks"]}
                self.assertEqual({name for name in phases if name.startswith("evaluate_")},
                                 {f"evaluate_{method}_{method.lower()}_grnn_range"})
                self.assertEqual(instance.report["model_plan"], tasks.model_plan("selected", self.request["selection"]))
                self.assertEqual(instance.report["not_run"], [])

    def test_selected_mfp_execute_has_no_neural_training_or_resume(self):
        for method in tasks.METHODS:
            for arch in ("Bartlett_MFP", "LFDMFP"):
                with self.subTest(method=method, arch=arch):
                    self.select(method, arch)
                    instance = self.instance()
                    code, calls = self.execute_mocked(instance)
                    self.assertEqual(code, 0)
                    calls["mfp"].assert_called_once_with(method, arch)
                    for name in ("neural", "grnn", "resume", "quick"):
                        calls[name].assert_not_called()
                    model = tasks.resolve_selection(method, arch)["model"]
                    phases = {row["name"] for row in instance.report["checks"]}
                    self.assertEqual({name for name in phases if name.startswith("evaluate_")},
                                     {f"evaluate_{method}_{model}"})
                    self.assertEqual(instance.report["model_plan"], tasks.model_plan("selected", self.request["selection"]))
                    self.assertEqual(instance.report["not_run"], [])

    def test_independent_filters_execute_the_complete_selected_plan(self):
        for method, network, neural_count, grnn_count, mfp_count in (
            ("SCM", None, 21, 1, 2),
            (None, "GRNN", 0, 2, 0),
            (None, "Bartlett_MFP", 0, 0, 2),
        ):
            self.select(method, network)
            instance = self.instance()
            code, calls = self.execute_mocked(instance)
            self.assertEqual(code, 0)
            self.assertEqual(calls["neural"].call_count, neural_count)
            self.assertEqual(calls["grnn"].call_count, grnn_count)
            self.assertEqual(calls["mfp"].call_count, mfp_count)
            calls["resume"].assert_not_called()
            self.assertEqual(instance.report["model_plan"], tasks.model_plan("selected", self.request["selection"]))
            if method == "SCM" and network is None:
                self.assertEqual({job["architecture"] for job in instance.report["model_plan"]}, set(tasks.ARCHITECTURES))
                self.assertIn(mock.call("SCM", "scm_niu_fnn_range"), calls["neural"].call_args_list)
                self.assertIn(mock.call("SCM", "scm_aca_paper_range"), calls["neural"].call_args_list)
                self.assertIn(mock.call("SCM", "scm_aca_author_range"), calls["neural"].call_args_list)
                self.assertIn(mock.call("SCM", "scm_ld_paper_range"), calls["neural"].call_args_list)
                self.assertIn(mock.call("SCM", "scm_mtcl_paper_range"), calls["neural"].call_args_list)

    def test_id_must_describe_the_actual_frozen_filters(self):
        self.request["selection"] = self.manifest["selection"] = {"method": "RBD", "network": "GRNN"}
        self.write_inputs()
        with self.prefix(), self.assertRaisesRegex(ValueError, "Run ID parameters"):
            self.instance().setup()

    def test_existing_suites_preserve_validation_and_model_scope(self):
        for suite, neural_count, grnn_count, mfp_count, resume_count in (
            ("quick", 0, 0, 0, 0),
            ("smoke", 2, 2, 0, 1),
            ("experiment", 20, 2, 4, 1),
        ):
            with self.subTest(suite=suite):
                self.select(suite=suite)
                instance = self.instance()
                code, calls = self.execute_mocked(instance)
                self.assertEqual(code, 0)
                self.assertEqual([call.args[0] for call in calls["quick"].call_args_list], ["python_quick", "data_numerical"])
                self.assertEqual(calls["neural"].call_count, neural_count)
                self.assertEqual(calls["grnn"].call_count, grnn_count)
                self.assertEqual(calls["mfp"].call_count, mfp_count)
                self.assertEqual(calls["grnn"].call_args_list,
                                 [] if suite == "quick" else [mock.call(method) for method in tasks.METHODS])
                self.assertEqual(calls["resume"].call_count, resume_count)
                if suite == "smoke":
                    self.assertEqual(calls["neural"].call_args_list, [mock.call("RBD", "complex_cnn_range"), mock.call("SCM", "scm_complex_cnn_range")])
                if suite == "experiment":
                    self.assertIn(mock.call("SCM", "scm_resnet50_range"), calls["neural"].call_args_list)
                    self.assertIn(mock.call("SCM", "scm_mtcl_net_range"), calls["neural"].call_args_list)
                    self.assertIn(mock.call("SCM", "LFDMFP"), calls["mfp"].call_args_list)
                self.assertNotIn("selection", instance.report)
                self.assertEqual(instance.report["model_plan"], tasks.model_plan(suite))
                self.assertEqual(instance.report["not_run"], [])

    def test_selected_setup_rejects_schema_and_model_mapping_tampering(self):
        original = copy.deepcopy(self.request)
        mutations = (
            lambda r: r.pop("pack"),
            lambda r: r.update(pack="other_pack"),
            lambda r: r.pop("selection"),
            lambda r: r.update(unrecognized=True),
            lambda r: r.update(schema_version=True),
            lambda r: r["selection"].update(model="complex_cnn_range"),
            lambda r: r["selection"].update(method="RBD", architecture="GRNN", model="scm_grnn_range"),
            lambda r: r["selection"].update(architecture="resnet18"),
            lambda r: r["selection"].update(extra=True),
            lambda r: r["selection"].pop("network"),
        )
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                self.request = copy.deepcopy(original)
                mutate(self.request)
                self.write_inputs()
                with self.prefix(), self.assertRaises(ValueError):
                    self.instance().setup()

    def test_manifest_cannot_substitute_another_experiment_pack(self):
        self.manifest["pack"] = "other_pack"
        self.write_inputs()
        with self.prefix(), self.assertRaisesRegex(ValueError, "Manifest pack"):
            self.instance().setup()

    def test_request_manifest_selection_must_be_identical_and_canonical(self):
        for value in (None, {"method": "SCM", "architecture": "ResNet18", "model": "scm_real_cnn_range"}, tasks.resolve_selection("SCM", "ResNet50")):
            with self.subTest(selection=value):
                if value is None:
                    self.manifest.pop("selection", None)
                else:
                    self.manifest["selection"] = value
                self.write_inputs()
                with self.prefix(), self.assertRaises(ValueError):
                    self.instance().setup()
        self.select(suite="quick")
        self.request["selection"] = tasks.resolve_selection("RBD", "complex_CNN")
        self.write_inputs()
        with self.prefix(), self.assertRaisesRegex(ValueError, "request schema"):
            self.instance().setup()
        self.request.pop("selection")
        self.manifest["selection"] = tasks.resolve_selection("RBD", "complex_CNN")
        self.write_inputs()
        with self.prefix(), self.assertRaisesRegex(ValueError, "manifests cannot"):
            self.instance().setup()

    def test_selected_failure_only_lists_selected_dependent_work(self):
        for method, architecture, evaluation in (
            ("SCM", "ResNet18", "evaluate_SCM_scm_resnet18_range"),
            ("RBD", "GRNN", "evaluate_RBD_rbd_grnn_range"),
            ("SCM", "GRNN", "evaluate_SCM_scm_grnn_range"),
            ("SCM", "LFDMFP", "evaluate_SCM_scm_lfdmfp_range"),
        ):
            with self.subTest(architecture=architecture):
                self.select(method, architecture)
                instance = self.instance()
                code, calls = self.execute_mocked(instance, environment_failure=True)
                self.assertEqual(code, 1)
                self.assertEqual(set(instance.report["not_run"]), {"original_data_identity", "data_generation", "dataset_contract", evaluation, "visualization", "source_unchanged_after_validation"})
                self.assertEqual(instance.report["checks"][-1]["status"], "FAIL")
                self.assertEqual(json.loads((self.run / "export/data/report.json").read_text()), instance.report)
                for name in ("quick", "identity", "neural", "grnn", "mfp", "resume", "visualization"):
                    calls[name].assert_not_called()

    def test_failed_setup_keeps_conservative_snapshot_expectation(self):
        self.manifest["selection"] = {"method": "SCM", "network": "GRNN"}
        self.write_inputs()
        instance = self.instance()
        with self.prefix():
            self.assertEqual(instance.execute(), 1)
        self.assertEqual(instance.report["not_run"], [])
        self.assertEqual([(row["name"], row["status"]) for row in instance.report["checks"]], [("snapshot_integrity", "FAIL")])
        self.assertIn("selection differs", instance.report["error"])
        self.assertEqual(json.loads((self.run / "export/data/report.json").read_text()), instance.report)

    def prepare_operation(self):
        instance = self.instance()
        with self.prefix():
            instance.setup()
        instance.dataset_dirs = {method: str(self.project / "outputs/Datasets" / method) for method in ("RBD", "SCM")}
        return instance

    def predictions(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "fixture_predictions_1008_120000.csv").write_text("sample,source_segment_idx,window_center_s,pred_range_km,true_range_km,abs_error_km\n0,5,4.5,2.25,2.0,0.25\n")

    def test_neural_commands_use_fresh_training_and_explicit_best_checkpoint(self):
        instance = self.prepare_operation()
        model = "scm_resnet18_range"
        output = self.project / "outputs/networks_results/SCM" / model
        best = output / "train_outputs/fixture_best_1008_120000.pt"

        def command(name, argv, timeout):
            if name.startswith("train_"):
                best.parent.mkdir(parents=True)
                best.write_bytes(b"checkpoint fixture")
                history = [{"epoch": epoch, "train_loss": 1.0, "val_loss": 1.0, "train_mae_km": 1.0, "val_mae_km": 1.0, "val_rmse_km": 1.0} for epoch in range(1, self.config["training"]["epochs"] + 1)]
                worker.write_json(best.parent / "fixture_history_1008_120000.json", history)
            else:
                self.predictions(output / "test_outputs")

        with mock.patch.object(instance, "command", side_effect=command) as commands, mock.patch.object(instance, "test_rows", return_value=[(5, 4.5, 2.0)]):
            result = instance.train_predict("SCM", model)
        train, predict = [call.args[1] for call in commands.call_args_list]
        self.assertEqual(train[3:8], ["train", "--method", "SCM", "--model", model])
        self.assertIn("--no-resume", train)
        self.assertEqual(train[train.index("--epochs") + 1], str(self.config["training"]["epochs"]))
        self.assertEqual(train[train.index("--device") + 1], "cuda")
        self.assertEqual(predict[predict.index("--checkpoint") + 1], str(best))
        self.assertEqual(predict[predict.index("--batch-size") + 1], str(self.config["training"]["batch_size"]))
        self.assertNotIn("--train-subsample-stride", train)
        self.assertIn("--no-plot", predict)
        self.assertFalse(list(output.rglob("*.pdf")))
        self.assertEqual(result["checkpoint"], str(best))
        self.assertEqual(result["mae_km"], 0.25)

    def test_subsample_strides_forwarded_for_neural_and_grnn(self):
        self.select("SCM", "complex_FreqConformer_LD")
        self.config["training"]["train_subsample_stride"] = 4
        self.request["config"] = copy.deepcopy(self.config)
        self.manifest["config_sha256"] = hashlib.sha256(
            json.dumps(self.config, sort_keys=True).encode()
        ).hexdigest()
        worker.write_json(self.run / "request.json", self.request)
        worker.write_json(self.run / "manifest.json", self.manifest)
        instance = self.prepare_operation()
        model = tasks.resolve_selection("SCM", "complex_FreqConformer_LD")["model"]
        output = self.project / "outputs/networks_results/SCM" / model
        best = output / "train_outputs/fixture_best_1008_120000.pt"

        def neural_cmd(name, argv, timeout):
            if name.startswith("train_"):
                best.parent.mkdir(parents=True)
                best.write_bytes(b"checkpoint fixture")
                history = [
                    {
                        "epoch": e,
                        "train_loss": 0.1,
                        "val_loss": 0.2,
                        "train_mae_km": 0.1,
                        "val_mae_km": 0.2,
                        "val_rmse_km": 0.3,
                    }
                    for e in range(1, self.config["training"]["epochs"] + 1)
                ]
                worker.write_json(best.parent / "fixture_history_1008_120000.json", history)
            else:
                self.predictions(output / "test_outputs")

        with mock.patch.object(instance, "command", side_effect=neural_cmd) as commands, mock.patch.object(
            instance, "test_rows", return_value=[(5, 4.5, 2.0)]
        ):
            instance.train_predict("SCM", model)
        train_argv = commands.call_args_list[0].args[1]
        self.assertEqual(train_argv[train_argv.index("--train-subsample-stride") + 1], "4")

        self.select("SCM", "GRNN")
        self.config["grnn"]["reference_subsample_stride"] = 8
        self.request["config"] = copy.deepcopy(self.config)
        self.manifest["config_sha256"] = hashlib.sha256(
            json.dumps(self.config, sort_keys=True).encode()
        ).hexdigest()
        worker.write_json(self.run / "request.json", self.request)
        worker.write_json(self.run / "manifest.json", self.manifest)
        grnn_instance = self.prepare_operation()
        grnn_model = tasks.resolve_selection("SCM", "GRNN")["model"]
        grnn_out = self.project / "outputs/networks_results/SCM" / grnn_model
        reference = grnn_out / "reference_outputs/fixture_reference_1008_120000.pt"

        def grnn_cmd(name, argv, timeout):
            if name == "grnn_SCM_build":
                reference.parent.mkdir(parents=True)
                reference.write_bytes(b"reference fixture")
            else:
                self.predictions(grnn_out / "test_outputs")

        with mock.patch.object(grnn_instance, "command", side_effect=grnn_cmd) as grnn_commands, mock.patch.object(
            grnn_instance, "test_rows", return_value=[(5, 4.5, 2.0)]
        ):
            grnn_instance.grnn("SCM")
        build_argv = grnn_commands.call_args_list[0].args[1]
        self.assertEqual(build_argv[build_argv.index("--reference-subsample-stride") + 1], "8")

    def test_grnn_commands_only_build_and_predict_explicit_reference(self):
        for method in tasks.METHODS:
            with self.subTest(method=method):
                self.select(method, "GRNN")
                instance = self.prepare_operation()
                model = tasks.resolve_selection(method, "GRNN")["model"]
                output = self.project / "outputs/networks_results" / method / model
                reference = output / "reference_outputs/fixture_reference_1008_120000.pt"

                def command(name, argv, timeout):
                    if name == f"grnn_{method}_build":
                        reference.parent.mkdir(parents=True)
                        reference.write_bytes(b"reference fixture")
                    else:
                        self.predictions(output / "test_outputs")

                with mock.patch.object(instance, "command", side_effect=command) as commands, mock.patch.object(instance, "test_rows", return_value=[(5, 4.5, 2.0)]):
                    result = instance.grnn(method)
                self.assertEqual([call.args[0] for call in commands.call_args_list],
                                 [f"grnn_{method}_build", f"grnn_{method}_predict"])
                build, predict = [call.args[1] for call in commands.call_args_list]
                self.assertEqual(build[3], "build")
                self.assertEqual(predict[3], "predict")
                self.assertIn("--cv-folds", build)
                self.assertIn("--sigma-candidates", build)
                for argv in (build, predict):
                    self.assertNotIn("--epochs", argv)
                    self.assertNotIn("train", argv)
                    self.assertNotIn("--model", argv)
                    self.assertEqual(argv[argv.index("--method") + 1], method)
                    self.assertEqual(argv[argv.index("--data") + 1], instance.dataset_dirs[method])
                self.assertEqual(predict[predict.index("--reference") + 1], str(reference))
                self.assertEqual(predict[predict.index("--batch-size") + 1], str(self.config["grnn"]["batch_size"]))
                self.assertIn("--no-plot", predict)
                self.assertFalse(list(output.rglob("*.pdf")))
                self.assertEqual((result["method"], result["model"]), (method, model))
                self.assertEqual(result["reference"], str(reference))
                self.assertEqual(result["mae_km"], 0.25)

    def test_mfp_commands_only_build_and_predict_explicit_reference(self):
        integration_flags = {
            "lfd_integration_max_cell_m": "--lfd-integration-max-cell-m",
            "lfd_integration_rtol": "--lfd-integration-rtol",
            "lfd_integration_max_refinements": "--lfd-integration-max-refinements",
        }
        for overrides in ({}, {"lfd_integration_max_cell_m": .5,
                               "lfd_integration_rtol": 2e-6,
                               "lfd_integration_max_refinements": 6}):
            self.config["mfp"] = dict(overrides)
            for method in tasks.METHODS:
                for arch, processor in (("Bartlett_MFP", "bartlett"), ("LFDMFP", "lfdmfp")):
                    with self.subTest(method=method, arch=arch, overrides=overrides):
                        self.select(method, arch)
                        instance = self.prepare_operation()
                        model = tasks.resolve_selection(method, arch)["model"]
                        output = self.project / "outputs/networks_results" / method / model
                        reference = output / "reference_outputs/fixture_reference_1008_120000.pt"
                        summary = output / "reference_outputs/fixture_mfp_summary_1008_120000.json"

                        def command(name, argv, timeout):
                            if name == f"mfp_{method}_{model}_build":
                                reference.parent.mkdir(parents=True, exist_ok=True)
                                reference.write_bytes(b"mfp reference fixture")
                                summary.write_text('{"status":"ok"}')
                            else:
                                self.predictions(output / "test_outputs")

                        with mock.patch.object(instance, "command", side_effect=command) as commands, mock.patch.object(instance, "test_rows", return_value=[(5, 4.5, 2.0)]):
                            result = instance.mfp(method, arch)
                        self.assertEqual([call.args[0] for call in commands.call_args_list],
                                         [f"mfp_{method}_{model}_build", f"mfp_{method}_{model}_predict"])
                        build, predict = [call.args[1] for call in commands.call_args_list]
                        self.assertEqual(build[3], "build")
                        self.assertEqual(predict[3], "predict")
                        for argv in (build, predict):
                            self.assertNotIn("--epochs", argv)
                            self.assertNotIn("train", argv)
                            self.assertEqual(argv[argv.index("--method") + 1], method)
                            self.assertEqual(argv[argv.index("--processor") + 1], processor)
                            self.assertEqual(argv[argv.index("--data") + 1], instance.dataset_dirs[method])
                        effective = config.mfp_config(self.config)
                        for field, flag in integration_flags.items():
                            if processor == "lfdmfp":
                                self.assertEqual(build.count(flag), 1)
                                self.assertEqual(build[build.index(flag) + 1], str(effective[field]))
                                if not overrides and field == "lfd_integration_max_refinements":
                                    self.assertEqual(build[build.index(flag) + 1], "6")
                            else:
                                self.assertNotIn(flag, build)
                            # Prediction consumes the reference's frozen quadrature;
                            # it never accepts a second set of build-only controls.
                            self.assertNotIn(flag, predict)
                        self.assertEqual(predict[predict.index("--reference") + 1], str(reference))
                        self.assertIn("--no-plot", predict)
                        self.assertEqual((result["method"], result["model"]), (method, model))
                        self.assertEqual(result["reference"], str(reference))
                        self.assertEqual(result["mae_km"], 0.25)

    def test_list_selection_forwarding_and_independent_per_method_windows(self):
        self.config["training"].update(
            val_split_mode="blocked",
            val_gap_s=15.0,
            normalize_input=False,
            predict_batch_size=32,
            lr=1e-3,
            weight_decay=5e-5,
            dropout=0.25,
        )
        self.config["grnn"].update(
            cv_folds=0,
            spread=0.35,
            sigma_candidates=[],
            standardize_input=True,
            per_sample_channel_norm=True,
            predict_batch_size=256,
            max_reference_samples=50,
            max_validation_samples=20,
            max_predict_samples=1,
        )
        self.select(selection_override={"methods": ["SCM"], "networks": ["complex_CNN", "GRNN"]})
        instance = self.prepare_operation()
        model = "scm_complex_cnn_range"
        output = self.project / "outputs/networks_results/SCM" / model
        best = output / "train_outputs/fixture_best_1008_120000.pt"

        def neural_cmd(name, argv, timeout):
            if name.startswith("train_"):
                best.parent.mkdir(parents=True, exist_ok=True)
                best.write_bytes(b"checkpoint fixture")
                history = [
                    {
                        "epoch": ep,
                        "train_loss": 1.0,
                        "val_loss": 1.0,
                        "train_mae_km": 1.0,
                        "val_mae_km": 1.0,
                        "val_rmse_km": 1.0,
                    }
                    for ep in range(1, self.config["training"]["epochs"] + 1)
                ]
                worker.write_json(best.parent / "fixture_history_1008_120000.json", history)
            else:
                self.predictions(output / "test_outputs")

        with mock.patch.object(instance, "command", side_effect=neural_cmd) as commands, \
             mock.patch.object(instance, "test_rows", return_value=[(5, 4.5, 2.0)]):
            instance.train_predict("SCM", model)
        train_argv, predict_argv = [c.args[1] for c in commands.call_args_list]
        self.assertEqual(train_argv[train_argv.index("--val-split-mode") + 1], "blocked")
        self.assertEqual(train_argv[train_argv.index("--val-gap-s") + 1], "15.0")
        self.assertIn("--no-input-norm", train_argv)
        self.assertEqual(predict_argv[predict_argv.index("--batch-size") + 1], "32")

        grnn_out = self.project / "outputs/networks_results/SCM/scm_grnn_range"
        ref = grnn_out / "reference_outputs/fixture_reference_1008_120000.pt"

        def grnn_cmd(name, argv, timeout):
            if name == "grnn_SCM_build":
                ref.parent.mkdir(parents=True, exist_ok=True)
                ref.write_bytes(b"ref")
            else:
                self.predictions(grnn_out / "test_outputs")

        with mock.patch.object(instance, "command", side_effect=grnn_cmd) as g_commands, \
             mock.patch.object(instance, "test_rows", return_value=[(5, 4.5, 2.0), (10, 9.5, 3.0)]):
            instance.grnn("SCM")
        build_argv, g_pred_argv = [c.args[1] for c in g_commands.call_args_list]
        self.assertNotIn("--sigma-candidates", build_argv)
        self.assertEqual(build_argv[build_argv.index("--spread") + 1], "0.35")
        self.assertIn("--standardize-input", build_argv)
        self.assertIn("--per-sample-channel-norm", build_argv)
        self.assertEqual(build_argv[build_argv.index("--max-reference-samples") + 1], "50")
        self.assertEqual(g_pred_argv[g_pred_argv.index("--batch-size") + 1], "256")
        self.assertEqual(g_pred_argv[g_pred_argv.index("--max-predict-samples") + 1], "1")

        # Independent test windows across RBD and SCM pass; mismatch within SCM fails.
        self.select(suite="smoke")
        smoke_instance = self.instance()
        with ExitStack() as stack:
            stack.enter_context(self.prefix())
            stack.enter_context(mock.patch.object(smoke_instance, "environment", return_value={"cuda_available": True}))
            stack.enter_context(mock.patch.object(smoke_instance, "json_command", return_value={"status": "PASS"}))
            stack.enter_context(mock.patch.object(smoke_instance, "data_identity", return_value={"inputs": 24}))
            stack.enter_context(mock.patch.object(smoke_instance, "datasets"))
            stack.enter_context(
                mock.patch.object(
                    smoke_instance,
                    "train_predict",
                    side_effect=lambda m, mod: {"method": m, "model": mod, "source_segment_indices": [1, 2, 3] if m == "RBD" else [10, 20]},
                )
            )
            stack.enter_context(
                mock.patch.object(
                    smoke_instance,
                    "grnn",
                    side_effect=lambda m: {"method": m, "model": f"{m.lower()}_grnn_range", "source_segment_indices": [1, 2, 3] if m == "RBD" else [10, 20]},
                )
            )
            stack.enter_context(mock.patch.object(smoke_instance, "checkpoint_resume"))
            stack.enter_context(mock.patch.object(smoke_instance, "visualize", return_value={"status": "PASS"}))
            self.assertEqual(smoke_instance.execute(), 0)

        self.select(suite="smoke")
        bad_instance = self.instance()
        with ExitStack() as stack:
            stack.enter_context(self.prefix())
            stack.enter_context(mock.patch.object(bad_instance, "environment", return_value={"cuda_available": True}))
            stack.enter_context(mock.patch.object(bad_instance, "json_command", return_value={"status": "PASS"}))
            stack.enter_context(mock.patch.object(bad_instance, "data_identity", return_value={"inputs": 24}))
            stack.enter_context(mock.patch.object(bad_instance, "datasets"))
            stack.enter_context(
                mock.patch.object(
                    bad_instance,
                    "train_predict",
                    side_effect=lambda m, mod: {"method": m, "model": mod, "source_segment_indices": [1, 2] if m == "RBD" else [10, 20]},
                )
            )
            stack.enter_context(
                mock.patch.object(
                    bad_instance,
                    "grnn",
                    side_effect=lambda m: {"method": m, "model": f"{m.lower()}_grnn_range", "source_segment_indices": [1, 2] if m == "RBD" else [10, 21]},
                )
            )
            stack.enter_context(mock.patch.object(bad_instance, "checkpoint_resume"))
            stack.enter_context(mock.patch.object(bad_instance, "visualize", return_value={"status": "PASS"}))
            self.assertEqual(bad_instance.execute(), 1)
        self.assertIn("SCM models did not evaluate the same test source windows", bad_instance.report["error"])

    def test_ablation_flags_forwarding_in_train_predict_and_checkpoint_resume(self):
        ablation_flags = (
            "--mtcl-lambda-cl",
            "--no-striation-branch",
            "--no-contrast-calibration",
            "--no-hybrid-readout",
            "--no-proto-bc-backbone",
            "--no-proto-filter-mix",
            "--no-proto-rnc-loss",
            "--no-proto-local-residual",
            "--no-cproto-striation-branch",
            "--no-cproto-contrast-calibration",
            "--no-cproto-memory-rnc",
            "--no-cproto-multiscale-tangent",
            "--no-bproto-radial-clean",
            "--no-bproto-striation-product",
            "--no-bproto-hybrid-ld-readout",
            "--no-bproto-batch-renorm",
        )
        # 1) Default preset and explicit True booleans emit zero new CLI flags.
        for extra_training in (
            {},
            {
                "conformer_striation_branch": True,
                "conformer_contrast_calibration": True,
                "conformer_hybrid_readout": True,
                "proto_bc_backbone": True,
                "proto_filter_mix": True,
                "proto_rnc_loss": True,
                "proto_local_residual": True,
                "cproto_striation_branch": True,
                "cproto_contrast_calibration": True,
                "cproto_memory_rnc": True,
                "cproto_multiscale_tangent": True,
                "bproto_radial_clean": True,
                "bproto_striation_product": True,
                "bproto_hybrid_ld_readout": True,
                "bproto_batch_renorm": True,
            },
        ):
            self.config["training"].update(extra_training)
            self.select("SCM", "complex_FreqConformer_LD")
            instance = self.prepare_operation()
            model = tasks.resolve_selection("SCM", "complex_FreqConformer_LD")["model"]
            output = self.project / "outputs/networks_results/SCM" / model
            best = output / "train_outputs/fixture_best_1008_120000.pt"

            def default_cmd(name, argv, timeout, _best=best, _out=output):
                if name.startswith("train_"):
                    _best.parent.mkdir(parents=True, exist_ok=True)
                    _best.write_bytes(b"checkpoint fixture")
                    history = [
                        {
                            "epoch": ep,
                            "train_loss": 1.0,
                            "val_loss": 1.0,
                            "train_mae_km": 1.0,
                            "val_mae_km": 1.0,
                            "val_rmse_km": 1.0,
                        }
                        for ep in range(1, self.config["training"]["epochs"] + 1)
                    ]
                    worker.write_json(_best.parent / "fixture_history_1008_120000.json", history)
                else:
                    self.predictions(_out / "test_outputs")

            with mock.patch.object(instance, "command", side_effect=default_cmd) as commands, \
                 mock.patch.object(instance, "test_rows", return_value=[(5, 4.5, 2.0)]):
                instance.train_predict("SCM", model)
            train_argv, predict_argv = [c.args[1] for c in commands.call_args_list]
            for flag in ablation_flags:
                self.assertNotIn(flag, train_argv)
                self.assertNotIn(flag, predict_argv)

        # 2) Configured ablation fields forward exact flags to both train_predict and checkpoint_resume.
        self.config["training"].update(
            mtcl_lambda_cl=0.20,
            conformer_striation_branch=False,
            conformer_contrast_calibration=False,
            conformer_hybrid_readout=False,
            proto_bc_backbone=False,
            proto_filter_mix=False,
            proto_rnc_loss=False,
            proto_local_residual=False,
            cproto_striation_branch=False,
            cproto_contrast_calibration=False,
            cproto_memory_rnc=False,
            cproto_multiscale_tangent=False,
            bproto_radial_clean=False,
            bproto_striation_product=False,
            bproto_hybrid_ld_readout=False,
            bproto_batch_renorm=False,
        )
        self.select(selection_override={"methods": ["SCM"], "networks": ["mtcl_Net", "complex_FreqConformer_LD"]})
        instance = self.prepare_operation()
        model = tasks.resolve_selection("SCM", "mtcl_Net")["model"]
        output = self.project / "outputs/networks_results/SCM" / model
        best = output / "train_outputs/fixture_best_1008_120000.pt"
        last = output / "train_outputs/fixture_last_1008_120000.pt"

        def ablation_cmd(name, argv, timeout):
            if name.startswith("train_"):
                best.parent.mkdir(parents=True, exist_ok=True)
                best.write_bytes(b"checkpoint fixture")
                last.write_bytes(b"last checkpoint fixture")
                history = [
                    {
                        "epoch": ep,
                        "train_loss": 0.5,
                        "val_loss": 0.5,
                        "train_mae_km": 0.5,
                        "val_mae_km": 0.5,
                        "val_rmse_km": 0.5,
                    }
                    for ep in range(1, self.config["training"]["epochs"] + 1)
                ]
                worker.write_json(best.parent / "fixture_history_1008_120000.json", history)
            else:
                self.predictions(output / "test_outputs")

        with mock.patch.object(instance, "command", side_effect=ablation_cmd) as commands, \
             mock.patch.object(instance, "test_rows", return_value=[(5, 4.5, 2.0)]):
            instance.train_predict("SCM", model)
        train_argv, predict_argv = [c.args[1] for c in commands.call_args_list]
        self.assertEqual(train_argv[train_argv.index("--mtcl-lambda-cl") + 1], "0.2")
        self.assertIn("--no-striation-branch", train_argv)
        self.assertIn("--no-contrast-calibration", train_argv)
        self.assertIn("--no-hybrid-readout", train_argv)
        self.assertIn("--no-proto-bc-backbone", train_argv)
        self.assertIn("--no-proto-filter-mix", train_argv)
        self.assertIn("--no-proto-rnc-loss", train_argv)
        self.assertIn("--no-proto-local-residual", train_argv)
        self.assertIn("--no-cproto-striation-branch", train_argv)
        self.assertIn("--no-cproto-contrast-calibration", train_argv)
        self.assertIn("--no-cproto-memory-rnc", train_argv)
        self.assertIn("--no-cproto-multiscale-tangent", train_argv)
        self.assertIn("--no-bproto-radial-clean", train_argv)
        self.assertIn("--no-bproto-striation-product", train_argv)
        self.assertIn("--no-bproto-hybrid-ld-readout", train_argv)
        self.assertIn("--no-bproto-batch-renorm", train_argv)
        for flag in ablation_flags:
            self.assertNotIn(flag, predict_argv)

        resumed_ckpt = self.project / "outputs/resume_validation/SCM" / model / "train_outputs/resumed_last_1008_120100.pt"

        def resume_cmd(name, argv, timeout):
            self.assertEqual(name, "checkpoint_resume")
            resumed_ckpt.parent.mkdir(parents=True, exist_ok=True)
            resumed_ckpt.write_bytes(b"resumed checkpoint fixture")

        fake_torch = mock.MagicMock()
        fake_torch.load.side_effect = lambda path, **kwargs: (
            {"epoch": 2, "train_indices": [0, 1], "val_indices": [2]}
            if Path(path) == resumed_ckpt
            else {"epoch": 1, "train_indices": [0, 1], "val_indices": [2]}
        )
        with mock.patch.object(instance, "command", side_effect=resume_cmd) as resume_commands, \
             mock.patch.dict(sys.modules, {"torch": fake_torch}):
            instance.checkpoint_resume()
        resume_argv = resume_commands.call_args_list[0].args[1]
        self.assertEqual(resume_argv[resume_argv.index("--mtcl-lambda-cl") + 1], "0.2")
        self.assertIn("--no-striation-branch", resume_argv)
        self.assertIn("--no-contrast-calibration", resume_argv)
        self.assertIn("--no-hybrid-readout", resume_argv)
        self.assertIn("--no-proto-bc-backbone", resume_argv)
        self.assertIn("--no-proto-filter-mix", resume_argv)
        self.assertIn("--no-proto-rnc-loss", resume_argv)
        self.assertIn("--no-proto-local-residual", resume_argv)
        self.assertIn("--no-cproto-striation-branch", resume_argv)
        self.assertIn("--no-cproto-contrast-calibration", resume_argv)
        self.assertIn("--no-cproto-memory-rnc", resume_argv)
        self.assertIn("--no-cproto-multiscale-tangent", resume_argv)
        self.assertIn("--no-bproto-radial-clean", resume_argv)
        self.assertIn("--no-bproto-striation-product", resume_argv)
        self.assertIn("--no-bproto-hybrid-ld-readout", resume_argv)
        self.assertIn("--no-bproto-batch-renorm", resume_argv)


if __name__ == "__main__":
    unittest.main()
