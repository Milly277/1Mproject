# Molecular preprocessing and ML prediction

This directory implements single-molecule prediction of a TDDFT-level excitation energy from a ZINDO calculation and molecular descriptors.

## Files

| File or directory | Purpose |
|---|---|
| `one_mol_process_and_predict.py` | Command-line entry point: prepare one molecule, load ten models and their scalers, and save the mean prediction and fold-to-fold standard deviation. |
| `preprocess_functions.py` | Parse Gaussian logs and atomic hole/electron contributions, calculate descriptors, construct a PyTorch Geometric dataset, and write prediction files. |
| `gnn_embedding_classes.py` | Define `AttentiveFP_zindo_rdf_joint_dense_G`, graph attention layers, feature scaling, and a compatibility loader for saved scalers. |
| `xyz2mol.py` | Reconstruct molecular connectivity from atomic numbers and coordinates using RDKit. The source credits Jan H. Jensen and the Kim and Kim structure-conversion method. |
| [homo_output/](homo_output/README.md) | Split model archives, evaluation artifacts, and saved configuration script. |
| `__pycache__.zip` | Archived Python bytecode cache; not required for the source-based workflow. |

## Dependencies

The source imports NumPy, pandas, PyTorch, PyTorch Geometric, RDKit, and NetworkX. Saved scikit-learn scalers require scikit-learn when loaded. Use mutually compatible versions of these packages and a PyTorch version supporting the script's `torch.load(..., weights_only=True)` call.

There is currently no pinned environment specification. CUDA is optional: the script selects CUDA when available, otherwise CPU. The current model-loading call does not specify `map_location`, so checkpoint device compatibility should be checked on a CPU-only system.

## Required inputs

For a molecule with identifier `MOL_ID`:

| Location | Required file |
|---|---|
| `MAIN_DIR` | `MOL_ID_zindo.log`, containing an Input orientation block, a Molecular Orbital Coefficients section, and an excited-state-1 record. |
| `MULTIWFN_DIR` | `MOL_ID_atom_dens.out`, the comma-separated atomic contribution table produced by the Multiwfn helper. |
| `MODEL_DIR/fold_N/` | Both `model.pt` and `scalers.pkl`, for every integer N from 1 to 10. |

The atomic-contribution file must have this exact header:

```text
Basis,Type,Atom,Shell,Hole,Electron,Overlap,Diff
```

Keep atom ordering consistent between the ZINDO log and the contribution table. The preprocessing code uses the first Input orientation block in the ZINDO log; it is not a general parser for the final geometry of an optimization log.

The supplied script is an inference entry point. It does not accept a bare SMILES string as its only input, and it does not perform PM7, ZINDO, or Multiwfn calculations itself.

## Usage

After restoring all ten model folders, run:

```bash
python one_mol_process_and_predict.py MAIN_DIR MOL_ID ENERGY_OUT_DIR VALS_ONLY_OUT_DIR MODEL_DIR MULTIWFN_DIR
```

Example from the repository root, assuming the example molecule's files already exist:

```bash
python scripts/ML/one_mol_process_and_predict.py \
  /path/to/molecule MOL_000001 \
  /path/to/predictions /path/to/values \
  /path/to/restored_models /path/to/molecule
```

All six positional arguments are required. Output directories are created by the saving functions. `MODEL_DIR` is the parent of the extracted `fold_N` directories.

## Model inputs and architecture

The current prediction configuration combines:

- A molecular graph with 45 node features, including four additional per-atom descriptors: atomic potentials, Mulliken charges, hole contributions, and electron contributions.
- Ten bond features per directed edge.
- The ZINDO first excitation energy.
- A 726-component radial descriptor calculated from orbital contributions and interatomic distances. The inference script uses the vector returned as `homo_coeffs` to construct this descriptor.

The model uses 512 hidden graph channels, four graph layers, four molecule-level refinement steps, a 256-component graph readout, and a dense output block with widths 512, 256, and 32. A learned linear connection from the scaled ZINDO energy is added when `add_residual=True`.

Each fold's scalers transform the inputs and invert the predicted target scaling. The reported output is the predicted TDDFT-level energy, rather than a separately exported correction value.

## Outputs

| File | Contents |
|---|---|
| `ENERGY_OUT_DIR/MOL_ID.txt` | Mean energy prediction in eV, standard deviation, and timing information. |
| `VALS_ONLY_OUT_DIR/MOL_ID_val.txt` | Two comma-separated values: mean prediction and standard deviation, both in eV. |

The mean and standard deviation are calculated over ten predictions using `np.mean` and `np.std`. The standard deviation describes model disagreement; the code does not establish it as a calibrated error bar or confidence interval.

## Current reproducibility notes

- The script stops if any required fold or scaler is missing. The committed fold-3 archive parts are only 2 bytes each and must be replaced before ten-fold inference can succeed.
- The saved settings script in `homo_output/` refers to external training files and `net_cfg_save.py`; these are not included here.
- The inference script uses extra-feature indices `[41, 42, 43, 44]`, while the archived settings script records `[44, 45, 46, 47]`. Preserve the feature ordering associated with the actual checkpoints and verify this difference before attempting to reproduce training.
- No model inference or numerical reproduction was performed as part of this documentation update.
