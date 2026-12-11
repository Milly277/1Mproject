ML prediction

This directory contains the code for predicting a TDDFT-level excitation energy from ZINDO results and molecular descriptors. The model combines molecular graph features, atomic descriptors, the first ZINDO excitation energy, and a HOMO-based radial descriptor.

The required Python packages include NumPy, pandas, PyTorch, PyTorch Geometric, RDKit, NetworkX, and scikit-learn. All ten model folders must be extracted, with model.pt and scalers.pkl inside each fold_N directory.

The script performs prediction only; the PM7, ZINDO, and Multiwfn calculations must be completed first.
