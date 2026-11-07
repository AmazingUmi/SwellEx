# Documentation Index

Module guides under `guides/` mirror the three functional layers under `scripts/` (`data_processing/`, `network_training/`, `remote_workflow/`). Quick-start commands live in the root [README](../README.md) and [remote validation](guides/remote_workflow/run-and-validate.md); decoupled Colab/local notebooks live in [01_data_processing_cpu.ipynb](../notebooks/01_data_processing_cpu.ipynb) and [02_network_training_gpu.ipynb](../notebooks/02_network_training_gpu.ipynb).

- **Verified results & scientific boundaries**: [project-progress.md](project-progress.md)
- **Experiment reports & roadmap**: [report/README.md](report/README.md)
- **Reference literature**: [papers_reference/README.md](papers_reference/README.md) ([papers.xlsx](papers_reference/papers.xlsx))

## Experiment Pack

Only `base_pack` is active: generation (`scripts/data_processing/`), loaders and models (`scripts/network_training/`), and SSH workflow dispatch/plotting (`scripts/remote_workflow/`). Select it via `./scripts/run.sh base_pack ...`. Workflow run and dataset-cache manifests record `pack` identity (`status` and `fetch` reject cross-pack or pre-cleanup 13/15-model runs), while neural checkpoints, GRNN references, and MFP references enforce `method`, model, normalization, and `input_signature` contracts.

| Pack | Feature selections | Networks | Per-method / total | Data processing | Network training | Remote workflow |
|---|---|---|---|---|---|---|
| `base_pack` | `RBD`, `SCM` | `complex_CNN`, `complex_FreqResNet`, `ResNet18`, `ResNet50`, `niu_Classifier`, `complex_FreqResNet_LD`, `aca_ResConformer`, `mtcl_Net`, `GRNN`, `Bartlett_MFP`, `LFDMFP` | 11 / 22 | [HDF5 & splits](guides/data_processing/hdf5-datasets-and-splits.md) | [Neural](guides/network_training/neural-models.md), [GRNN](guides/network_training/grnn-method.md) | [Commands](guides/remote_workflow/run-and-validate.md), [defaults](guides/remote_workflow/workflow-config.md) |

`base_pack` trains independent neural regressors per feature route (`RBD` element vectors, `SCM` `i<=j` pairs), builds standalone `GRNN` kernel references, and evaluates normal-mode `Bartlett_MFP` / `LFDMFP` ambiguity surfaces from `.env` profiles. Compare runs only under matched splits, feature selections, and seeds. The ELM feature, `real_CNN`, joint-feature, data-scale and MoE experiments (code, documents and results) are archived: see the [archive index](../archive/README.md).

## Data Processing

| Topic | Guide |
|---|---|
| Raw inputs, HDF5 schema, feature math, windows, frequencies, and splits | [HDF5 datasets and split strategies](guides/data_processing/hdf5-datasets-and-splits.md) |
| Bartlett peak selection, sidelobe rejection, and `/rbd` diagnostics | [RBD multipath peak detection](guides/data_processing/rbd-multipath-detection.md) |

## Network Training

| Topic | Guide |
|---|---|
| Three-layer code boundaries, `DatasetBundle` contract, and adding models/loaders | [Python extension guide](guides/network_training/extension-guide.md) |
| Complex CNN, ResNet regressors, and target normalization | [Trainable model architecture](guides/network_training/neural-models.md) |
| Direct neural `train` / `predict` CLI, checkpoints, and resume | [Neural training and prediction](guides/network_training/neural-cli.md) |
| Two-route flattened features, Gaussian kernel math, and sigma CV | [Feature representations and GRNN](guides/network_training/grnn-method.md) |
| Direct GRNN `build` / `predict` CLI and reference artifacts | [GRNN CLI](guides/network_training/grnn-cli.md) |

## Remote Workflow

| Topic | Guide |
|---|---|
| `run.sh` commands, filters, run IDs, `status`/`fetch`, and `local-grnn` | [Run models and validation on haiqin](guides/remote_workflow/run-and-validate.md) |
| Workflow TOML parameters | [Workflow configuration defaults](guides/remote_workflow/workflow-config.md) |
| Source snapshot, `haiqin` paths, frozen `uv`/CUDA runtime, and dataset cache | [Frozen environment and remote run files](guides/remote_workflow/remote-environment.md) |
| Delivered `output/{data,figure}/` layout (retired results under `archive/output/`), PDF plots, and manual re-rendering | [Result figures and manual plotting](guides/remote_workflow/result-visualization.md) |

## Documentation Rules

- Keep one authority per topic inside its matching layer under `guides/` (`data_processing`, `network_training`, `remote_workflow`); link shared contracts instead of repeating tables.
- Distinguish `run.sh` workflow defaults from direct Python CLI defaults.
- Preserve each document's language; keep run logs in `output/data/` rather than design guides.
