# SwellEx Range Regression

Predict source range (km) from SwellEx-96 VLA recordings using RBD and SCM complex features with `complex_CNN` (historical control), `complex_FreqResNet` (dual-stream multi-scale complex residual network), `ResNet18`, `ResNet50`, and standalone `GRNN` regressors.

## Quick Start

Run from the **local project root**; generation, training, prediction, and plotting execute on `haiqin`.

| Task | Command |
|---|---|
| Run all 10 base models (`train_before`) | `./scripts/run.sh base_pack --preset train_before` |
| Run selected methods / networks | `./scripts/run.sh base_pack --preset train_before --method SCM --network complex_CNN complex_FreqResNet` |
| Query status / fetch results of a run | `./scripts/run.sh base_pack status --run 'RUN_ID'` / `./scripts/run.sh base_pack fetch --run 'RUN_ID'` |
| Inspect options without launching work | `./scripts/run.sh base_pack --help` |
| Run a custom or study TOML config | `./scripts/run.sh base_pack --config scripts/remote_workflow/presets/train_before.toml` |

- **Defaults & overrides**: `base_pack` alone runs preset `full` (both `RBD` and `SCM` across all 5 networks, 100 neural epochs, 5-fold GRNN sigma CV). Pass `--preset {full,train_before,train_after}` or `--config PATH` (mutually exclusive) to customize splits, multi-snapshot `[scm]`, or training hyperparameters; see [workflow commands](doc/guides/remote_workflow/run-and-validate.md) and [configuration defaults](doc/guides/remote_workflow/workflow-config.md).
- **Lifecycle & environment**: Replace `RUN_ID` with the complete ID printed after `Run:` (`status`/`fetch` take no `--preset`/`--method`/`--network` flags). Disconnection stops local monitoring only; remote workers continue in the locked Python 3.14 + CUDA `uv` environment on `haiqin` (local dispatch needs `uv`, Python 3.11+, Git, SSH, and `rsync`).

## Repository Layout

| Path | Contents |
|---|---|
| `scripts/data_processing/` | Pure CPU feature generation (`Origindata/` -> HDF5), dataset validation, and static `matlab_reference/` |
| `scripts/network_training/` | Pure HDF5 -> PyTorch/GRNN training and prediction: `neural/` (shared RBD/SCM runtime), `grnn/`, `common/`, and the model `catalog.py` |
| `scripts/remote_workflow/` | Shared CLI/pack dispatcher (`run.py`, `packs.py`, `pack_cli.py`), `haiqin` SSH workers (`remote.py`, `worker.py`), `presets/` (`{full,train_before,train_after}.toml` + `scm_multisnapshot/`), validation, and run report renderers |
| `doc/` | [Documentation index](doc/README.md): module guides under `doc/guides/{data_processing,network_training,remote_workflow}/` ([HDF5 contracts](doc/guides/data_processing/hdf5-datasets-and-splits.md), [models](doc/guides/network_training/neural-models.md), [remote workflow](doc/guides/remote_workflow/run-and-validate.md)), [experiment reports](doc/report/README.md), and [literature survey](doc/papers_reference/README.md) |
| `notebooks/` | Split Colab/local notebooks: [CPU data processing](notebooks/01_data_processing_cpu.ipynb) and [GPU training & analysis](notebooks/02_network_training_gpu.ipynb) |
| `output/data/<run_id>/`, `output/figure/<run_id>/` | Retrieved local reports/CSVs/logs and PDF figures (excluded from Git; indexed locally in `output/data/README.md`) |
| `archive/` | Retired code, documents, notebooks, and results (ELM, `real_CNN`, joint-feature, data-scale, MoE packs); see [archive index](archive/README.md) |
| `Origindata/`, `simulation/` | Raw SwellEx-96 inputs (untracked) and acoustic propagation model inputs |

See [project progress](doc/project-progress.md) for retained experimental results and scientific interpretation boundaries.
