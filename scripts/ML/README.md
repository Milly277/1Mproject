ML prediction

This directory contains the code for predicting a TDDFT-level excitation energy from ZINDO results and molecular descriptors. The model combines molecular graph features, atomic descriptors, the first ZINDO excitation energy, and a HOMO-based radial descriptor.

one_mol_process_and_predict.py runs the prediction. preprocess_functions.py prepares the molecular data, gnn_embedding_classes.py defines the model and scaling functions, and xyz2mol.py reconstructs molecular connectivity from atomic coordinates. The homo_output directory contains the model archives and evaluation outputs.

The required Python packages include NumPy, pandas, PyTorch, PyTorch Geometric, RDKit, NetworkX, and scikit-learn. Each molecule requires MOL_ID_zindo.log and the Multiwfn contribution file MOL_ID_atom_dens.out. The contribution file must have the header Basis,Type,Atom,Shell,Hole,Electron,Overlap,Diff. All ten model folders must be extracted, with model.pt and scalers.pkl inside each fold_N directory.

Run the script with six positional arguments in this order:
python one_mol_process_and_predict.py MAIN_DIR MOL_ID ENERGY_OUT_DIR VALS_ONLY_OUT_DIR MODEL_DIR MULTIWFN_DIR

MAIN_DIR contains the ZINDO log, MULTIWFN_DIR contains the atomic contribution file, and MODEL_DIR contains fold_1 through fold_10. The two output directories receive MOL_ID.txt, containing predictions and timing information, and MOL_ID_val.txt, containing the mean prediction and standard deviation in eV.

The reported standard deviation measures disagreement across the ten models. The script performs prediction only; the PM7, ZINDO, and Multiwfn calculations must be completed first.
