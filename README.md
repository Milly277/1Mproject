# 1Mproject

Data and scripts for ZINDO and TDDFT comparison in a high-throughput molecular discovery project.

## Project overview

This project investigates Suzuki–Miyaura coupling products using a SMILES → PM7 → ZINDO → machine-learning workflow, with TDDFT calculations used as reference calculations in the wider study. The aim is to identify coupling products with reduced first singlet excitation energy and appreciable oscillator strength.

The files currently committed here provide the batch calculation workflow, molecular descriptor preparation, single-molecule prediction code, and archived model outputs. The full molecular library, project-wide result tables, and TDDFT calculation scripts are not currently included in this repository.

## Repository guide

| Location | Description |
|---|---|
| [Data/](Data/README.md) | Dataset documentation and guidance for organizing calculation-result tables; currently contains only its README. |
| [scripts/](scripts/README.md) | SMILES batching, Slurm submission, PM7/ZINDO calculations, Multiwfn analysis, result extraction, and archiving. |
| [scripts/ML/](scripts/ML/README.md) | Molecular graph and descriptor preparation, model definitions, and single-molecule prediction. |
| [scripts/ML/homo_output/](scripts/ML/homo_output/README.md) | Fold-specific model archives, saved evaluation outputs, and model settings. |

## Calculation workflow

1. Supply a headerless SMILES file with one molecule per line: SMILES followed by a unique molecule identifier.
2. Split the input into lists and generate a Slurm job script for each list.
3. Generate three-dimensional structures and perform an MMFF94 conformer search and minimization with Open Babel.
4. Optimize the selected structure with PM7 in Gaussian.
5. Run a ZINDO single-point calculation, convert the checkpoint with `formchk`, and obtain hole/electron contributions with Multiwfn.
6. Construct molecular graphs, atomic descriptors, and a HOMO-based radial descriptor; predict the TDDFT-level excitation energy using ten fold-specific models.
7. Collect molecular properties, calculation status, predictions, and timing information in a CSV file.

See the linked READMEs for setup, command examples, required input names, and output formats.

## Software and setup

The workflow uses Linux/Bash, Slurm, Gaussian 16, Open Babel, Multiwfn, and Python. The Python code imports NumPy, pandas, PyTorch, PyTorch Geometric, RDKit, and NetworkX; restoring saved scalers also requires the packages used to serialize them, such as scikit-learn.

The supplied job scripts refer to site-specific module names, Conda environments, and absolute paths. Adapt these settings to your own system before running. This repository does not contain an environment lock file, and the documentation does not establish a tested combination of package versions.

## Downloading model files

The fold models are stored as split ZIP archives. Download all parts for each fold into the same directory and extract the matching `fold_N.zip` using a split-ZIP-capable tool. Prediction requires both `model.pt` and `scalers.pkl` under each of `fold_1/` through `fold_10/`.

**Current availability:** `fold_3.z01` and `fold_3.zip` are each only 2 bytes in the committed snapshot and cannot contain a usable model archive. They need to be replaced before the ten-fold prediction workflow can run. The remaining archives have not been integrity-tested or used for inference during this documentation update.

## Scope of this documentation

These instructions describe the committed code and archive contents. They do not indicate that the full workflow has been executed or that the uploaded model files reproduce the manuscript results. See the model README for the distinction between the saved fold evaluation table and the wider project's TDDFT benchmark datasets.
