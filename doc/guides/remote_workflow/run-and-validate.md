# Run Models and Validation on haiqin

## Common Commands

Run from the **local project root**. `scripts/run.sh` invokes standard-library `scripts/remote_workflow/run.py` (`pack_cli.py`, `packs.py`), snapshots local source, executes inside the [frozen CUDA environment](remote-environment.md) on `haiqin`, survives terminal disconnection, and delivers verified outputs on completion.

| Task | Command |
|---|---|
| Run all 22 `base_pack` models (`train_before`) | `./scripts/run.sh base_pack --preset train_before` |
| Run selected methods / networks | `./scripts/run.sh base_pack --preset train_before --method SCM --network complex_FreqResNet_LD mtcl_Net` |
| Check status / fetch results of a run | `./scripts/run.sh base_pack status --run 'RUN_ID'` / `./scripts/run.sh base_pack fetch --run 'RUN_ID'` |
| Inspect syntax without launching work | `./scripts/run.sh base_pack --help` |

Pass only `base_pack` and `RUN_ID` to `status`/`fetch` (plus `--config PATH` only if `remote.host`/`remote.workspace` was overridden). Manual `fetch` retrieves currently available exports once without blocking.

## Experiment Parameters

```text
./scripts/run.sh base_pack [--preset PRESET | --config PATH] [--method METHOD ...] [--network NETWORK ...] [--no-cache]
```

| Parameter | Default | Values and purpose |
|---|---|---|
| `PACK` | Required | `base_pack` (the only active pack; see [archive](../../../archive/README.md)) |
| `--preset` | `full` | `full`, `train_before`, or `train_after` (`scripts/remote_workflow/presets/<preset>.toml`) |
| `--method` | `experiment.methods` | `1..N` unique values from `RBD`, `SCM` (generates and validates only selected methods on demand) |
| `--network` | `experiment.networks` | `1..N` unique values from `complex_CNN`, `complex_FreqResNet`, `ResNet18`, `ResNet50`, `niu_Classifier`, `complex_FreqResNet_LD`, `aca_ResConformer`, `mtcl_Net`, `GRNN`, `Bartlett_MFP`, `LFDMFP` |
| `--config PATH` | Preset TOML | Complete custom or study TOML (e.g., `scripts/remote_workflow/presets/{scm_multisnapshot,complex_freq_resnet,academic_baselines}/...`, mutually exclusive with `--preset`; unknown/missing fields fail); see [configuration defaults](workflow-config.md) |
| `--no-cache` | Off | Force fresh HDF5 generation instead of reusing verified cached datasets |

For a fast pipeline smoke test, copy `presets/full.toml`, set `dataset.segment_end_s = 59.0` and `training.epochs = 1`, and pass `--config` to `validate` (`range_overlap` requires spanning closest approach, so `0–59 s` is invalid there).

## Task ID, Status, and Fetch

Experiment and validation launches print `Run:` with a descriptive ID (pack tag `base`; multi-item subsets join canonical names with `+`, and full sets use `all`):

```text
UTC_timestamp-pack-split-method-network-8hex
20261013T120000Z-base-before-SCM-complex_CNN+ResNet18-a1b2c3d4
20261013T120000Z-base-after-all-GRNN-a1b2c3d4
```

Runs recorded before the cleanup (15-model plan with ELM and `real_CNN`, or other pack tags) are historical evidence: active `status`/`fetch`/visualization validate against the active 22-model `base_pack` catalog (and `selected` subsets recorded in `report.json`) and reject unregistered legacy models.

| Status | Exit code | Meaning |
|---|---:|---|
| `STARTING` / `WAITING_FOR_RESOURCE` / `RUNNING` / `EXPORTING` | `2` | Active or queued behind the remote GPU lock |
| `PASS` | `0` | Pipeline completed |
| `FAIL` | `1` | Failed; run `fetch` to inspect `report.json` and `logs/` |

## Maintenance Commands

| Command | Scope and options |
|---|---|
| `check` | Preflight SSH, remote paths, `Origindata`, and `uv` (`--config` optional; skips CUDA execution) |
| `validate` | `--suite smoke` (default), `quick`, or `experiment`; accepts `--preset`/`--config` and `--no-cache` (`smoke` keeps configured intervals/epochs) |
| `status` / `fetch` | Requires `--run RUN_ID`; verifies retrieved files via `rsync` checksums and manifest SHA256 |
| `local-grnn` | `base_pack` only (`scripts/remote_workflow/local_grnn.py`): foreground local CPU `range_overlap` GRNN (`--method RBD\|SCM`, `--python PATH` for any local Python 3.11+ env with `numpy`/`scipy`/`h5py`/`torch`/`matplotlib` since `pyproject.toml` locks `uv` to Linux x86-64, `--preset train_before\|train_after` or `--config PATH`, optional `--data PATH`, `--output-root PATH`, `--no-plot`); see [standalone GRNN](../network_training/grnn-cli.md) |

## Results and Offline Comparison

- `output/data/<run_id>/`: `report.json`, `request.json`, `manifest.json`, `logs/`, CSVs/histories, and `delivery-verification.json` (archived studies live under `archive/output/`).
- `output/figure/<run_id>/`: Rendered PDFs (see [result visualization](result-visualization.md)). Raw HDF5, neural checkpoints, GRNN references, and MFP references stay on `haiqin`.
- Merge saved local `base_pack` run summaries offline without SSH via `python3 -B -m scripts.remote_workflow.compare_results [--input-dir output/data] [--output-dir output/data/comparison]` (`compare_results` enforces the active 22-model catalog, so pass an `--input-dir` excluding pre-cleanup 13/15-model runs `8574007c` and `a7b8f27d`).
