1Mproject

This repository contains scripts and model files for high-throughput screening of Suzuki–Miyaura coupling products. The project aims to identify molecules with reduced first singlet excitation energy and appreciable oscillator strength by comparing ZINDO and machine-learning predictions with TDDFT reference calculations.

The calculation workflow is SMILES → Open Babel structure generation and conformer selection → PM7 geometry optimization → ZINDO calculation → Multiwfn analysis → ML prediction. Molecular properties, calculation status, predictions, and timing information are collected in CSV files.

The scripts directory contains the calculation and job-submission scripts. scripts/ML contains preprocessing and prediction code, and scripts/ML/homo_output contains the ten fold-specific model archives and evaluation outputs. Data contains the Bo.csv and Br.csv result tables and the split Dimer01 and Dimer02 archives.

Running the workflow requires Gaussian 16, Open Babel, Multiwfn, Python, and the required Python packages, including PyTorch, PyTorch Geometric, RDKit, NumPy, pandas, NetworkX, and scikit-learn. Update the paths, software settings, Conda environments, and Slurm settings for your computing system before use.

For each model fold, download both fold_N.z01 and fold_N.zip into the same directory and extract fold_N.zip with 7-Zip or WinRAR. Each extracted fold_N directory must contain model.pt and scalers.pkl. Keep all ten fold directories under the model directory used by the prediction script.

Further usage details are provided in the README files within each directory.
