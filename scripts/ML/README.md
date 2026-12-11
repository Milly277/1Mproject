ML prediction

This directory contains the code for predicting a TDDFT-level excitation energy from ZINDO results and molecular descriptors.

The required Python packages include NumPy, pandas, PyTorch, PyTorch Geometric, RDKit, NetworkX, and scikit-learn. All ten model folders must be extracted, with model.pt and scalers.pkl inside each fold_N directory.

The PM7, ZINDO, and Multiwfn calculations must be completed first.
