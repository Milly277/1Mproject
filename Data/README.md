# Molecular datasets and calculation results

This directory is intended to document and organize molecular data and calculation results for the ZINDO/ML/TDDFT comparison.

**Current contents:** this directory contains only this README. No molecular dataset, benchmark CSV, or raw Gaussian calculation files have been uploaded here in the snapshot inspected. The descriptions below give guidance for subsequent data deposits, rather than a list of files already available.

## Dataset groups in the study

The wider project compares a randomly selected group of 3,000 molecules with a group of 8,000 molecules selected for large predicted reductions in first singlet excitation energy. Keep these groups clearly identified when uploading their results, and record the exact number of successfully calculated and analyzed molecules separately from the nominal group size.

## Information to include with each dataset

| Information | Description |
|---|---|
| Dataset identity | Selection group, selection criteria, and any exclusions or failed calculations. |
| Molecular identity | Stable molecule identifier, input SMILES, and the molecular representation used for each calculation stage. |
| Coupling partners | Reactant identifiers or a mapping to the two precursor structures where available. |
| Computational method | Geometry-optimization method, excited-state method, basis set, solvent settings if used, and software version. |
| ZINDO results | Excitation energies, oscillator strengths, and any orbital properties included in the analysis. |
| ML results | Predicted energy and, if available, standard deviation across fold-specific models. |
| TDDFT reference results | Reference excitation energies and oscillator strengths, with units and state labels. |
| Calculation status | Convergence/termination status and explicit missing-value conventions. |

Use eV for energy columns, nm for wavelength columns, and dimensionless values for oscillator strengths, unless another unit is explicitly stated. Document the sign convention for energy shifts and prediction errors, including how the product is compared with its coupling partners.

## Relationship to the calculation scripts

The workflow in [scripts/](../scripts/README.md) writes a per-list `<LISTNAME>_Data.csv` with molecular identity, ZINDO properties, ML predictions, and timing fields. Its `Range` column is the standard deviation across the ten ML predictions, not a maximum-minus-minimum range.

Those generated CSV files do not automatically include TDDFT reference results. If separate tables are merged, use stable molecule identifiers and verify structural correspondence before calculating errors or comparing methods.

The similarly named [scripts/Data.zip](../scripts/Data.zip) contains the result-extraction helper `Data/Data_time_HOLU.py`; it is not an archive of the study's molecular datasets. The saved evaluation CSV in [scripts/ML/homo_output/](../scripts/ML/homo_output/README.md) is a model-fold evaluation artifact and should be distinguished from the molecular benchmark tables.

## Guidance for future uploads

- Preserve a header row and provide a column dictionary for each CSV.
- Identify whether the deposited data are raw outputs, processed results, or analysis subsets.
- If a table is divided into parts, repeat its header, number the parts, and record the expected total row count.
- For split binary archives, document every required part and the extraction method.
- If raw outputs are deposited elsewhere, add a persistent download link and a description of the corresponding files here.
- Record the repository commit or data version used for a reported analysis.
