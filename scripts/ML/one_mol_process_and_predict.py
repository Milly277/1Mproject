# -*- coding: utf-8 -*-
"""
One-molecule prediction script — rewritten to correctly process only ONE molecule
and avoid IDE-mode behavior.
"""

import sys, os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pandas as pd
import numpy as np
import time
import warnings, copy
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

# --- Import project utilities ---
from preprocess_functions import (
    process_log, sum_particle_contributions_by_atom, format_log_to_dataframe,
    get_zindo_nocc, build_ao_atom_mapping, get_homo_lumo_coeffs,
    aggregate_orbital_contributions_per_atom, calculate_f, set_parameters,
    MoleculeDataset, save_full_output, save_prediction_values
)

from gnn_embedding_classes import (
    load_scalers_robust, scale_feats, AttentiveFP_zindo_rdf_joint_dense_G
)

# ============================================================
# 1. Parse Arguments — SCRIPT MUST receive all arguments from SLURM
# ============================================================
if len(sys.argv) != 7:
    print("\n[ERROR] Incorrect number of arguments.")
    print("Usage:")
    print("python one_mol_process_and_predict.py MAIN_DIR MOL_ID ENERGY_OUT_DIR VALS_ONLY_OUT_DIR MODEL_DIR MULTIWFN_DIR\n")
    sys.exit(1)

main_dir            = sys.argv[1]
mol_id              = sys.argv[2]
energy_pred_path    = sys.argv[3]
vals_only_pred_path = sys.argv[4]
model_dir           = sys.argv[5]
multiwfn_dir        = sys.argv[6]

print(f"\n[INFO] Running one-molecule prediction")
print(f"[INFO] main_dir       = {main_dir}")
print(f"[INFO] mol_id         = {mol_id}")
print(f"[INFO] model_dir      = {model_dir}")
print(f"[INFO] multiwfn_dir   = {multiwfn_dir}")
print(f"[INFO] output(pred)   = {energy_pred_path}")
print(f"[INFO] output(vals)   = {vals_only_pred_path}\n")

# ============================================================
# 2. Load ZINDO LOG and MULTIWFN data
# ============================================================
t_load_start = time.time()

# --- Get ZINDO log data ---
zindo_log_data = process_log(mol_id, main_dir)
coords = zindo_log_data[6]

# --- Load MultiWfn output ---
multiwfn_log_path = os.path.join(multiwfn_dir, f"{mol_id}_atom_dens.out")
df = format_log_to_dataframe(multiwfn_log_path)
df["Hole"] = df["Hole"].astype(float)
df["Electron"] = df["Electron"].astype(float)
particle_density_data = df[["Basis", "Type", "AtomIndex(Element)", "Shell", "Hole", "Electron"]].values.tolist()

hole, elec = sum_particle_contributions_by_atom(particle_density_data)

# ============================================================
# 3. Compute radial functions (RDF)
# ============================================================
n_occ = get_zindo_nocc(elements=zindo_log_data[7])
ao_atom_indices = build_ao_atom_mapping(zindo_log_data[7])

homo_coeffs, lumo_coeffs = get_homo_lumo_coeffs(
    n_occ,
    coeffs=zindo_log_data[10]
)

homo_atom_contrib = aggregate_orbital_contributions_per_atom(homo_coeffs, ao_atom_indices)

r_list, g_norm, g_const, threshold = set_parameters(
    r_min=0.5, r_max=15, r_delta=0.02, sigma=0.05, threshold=0.65
)

rdf = calculate_f(coords, homo_atom_contrib, r_list, g_norm, g_const, threshold)

# ============================================================
# 4. Build data dict for model input
# ============================================================
data_dict = {
    "mol_id": mol_id,
    "smiles": None,
    "e_zindo": zindo_log_data[2],
    "e_tddft": 0,
    "elements": zindo_log_data[7],
    "coords": coords,
    "atom_mulliken": zindo_log_data[16],
    "atom_potentials": zindo_log_data[14],
    "hole_densities_per_atom": hole,
    "elec_densities_per_atom": elec,
    "rdf": rdf,
    "MorganFP": None
}

extra_feature_headers = [
    "atom_potentials", "atom_mulliken",
    "hole_densities_per_atom", "elec_densities_per_atom"
]

dataset = MoleculeDataset(data_dict, extra_feature_headers=extra_feature_headers)

t_load_end = time.time()

# ============================================================
# 5. Model configuration
# ============================================================
extra_feat_cols = [41, 42, 43, 44]
model_variant = "AttentiveFP_zindo_rdf_joint_dense_G"
batch_size = 32
add_residual = True

gnn_cfg = {
    "gnn_in_channels": 45,
    "gnn_hidden_channels": 512,
    "gnn_out_channels": 512,
    "gnn_num_layers": 4,
    "gnn_num_timesteps": 4,
    "gnn_edge_dim": 10,
    "gnn_dropout": 0.2,
    "gnn_activation": nn.GELU(),
}

gnn_dense_cfg = {
    "input_dim": gnn_cfg["gnn_hidden_channels"],
    "neurons": [256],
    "activations": [None],
    "dropout": [0.0],
    "use_BatchNorm": False,
}

dense_final_cfg = {
    "input_dim": 256 + 726 + 1,
    "target_output_dim": 1,
    "neurons": [512, 256, 32],
    "activations": [nn.GELU()] * 3,
    "dropout": [0.2, 0.2, 0.2],
    "use_BatchNorm": True,
}

gnn_cfg["gnn_final_dense_cfg"] = gnn_dense_cfg

# ============================================================
# 6. K-fold prediction loop
# ============================================================
n_kfolds = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pred_list = []
pred_raw_list = []
time_list = []

t_loop_start = time.time()

for i in range(1, n_kfolds + 1):
    print(f"[INFO] Fold {i}")

    dataset_i = copy.deepcopy(dataset)
    data = dataset_i[0]

    model_path = os.path.join(model_dir, f"fold_{i}", "model.pt")
    scaler_path = os.path.join(model_dir, f"fold_{i}", "scalers.pkl")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scalers = load_scalers_robust(scaler_path)

    try:
        model = AttentiveFP_zindo_rdf_joint_dense_G(
            1, gnn_cfg, dense_final_cfg, add_residual
        ).to(device)

        state_dict = torch.load(model_path, weights_only=True)
        model.load_state_dict(state_dict)

        scalers["extras_cols"] = extra_feat_cols

        x, e_zindo = scale_feats(data, scalers)
        data.x = x
        data.e_zindo = e_zindo

        loader = DataLoader([data], batch_size=1, shuffle=False)
        data = next(iter(loader)).to(device)

        with torch.no_grad():
            model.eval()
            t1 = time.time()
            out = model(
                data.x, data.edge_index, data.edge_attr,
                data.batch, data.e_zindo.view(-1, 1),
                data.rdf.view(-1, len(rdf))
            )
        t2 = time.time()

        pred_raw = float(out.cpu().numpy().reshape(-1)[0])
        pred = float(scalers["E_tddft"].inverse_transform(out.cpu().numpy().reshape(-1, 1))[0][0])
        dt = t2 - t1

    except Exception as e:
        print(f"[ERROR] Exception in fold {i}: {e}")
        sys.exit(1)

    pred_raw_list.append(pred_raw)
    pred_list.append(pred)
    time_list.append(dt)

t_loop_end = time.time()

# ============================================================
# 7. Calculate statistics
# ============================================================
pred_avg = np.mean(pred_list)
pred_err = np.std(pred_list)
avg_time = np.mean(time_list)

print(f"\n===== RESULT for {mol_id} =====")
print(f"E_tddft prediction (eV): {pred_avg:.4f} ± {pred_err:.4f}")
print(f"Time per fold: {(1000*avg_time):.3f} ms")
print(f"Loading time: {t_load_end - t_load_start:.3f} s")
print(f"Prediction time: {t_loop_end - t_loop_start:.3f} s")
print(f"TOTAL time: {t_loop_end - t_load_start:.3f} s\n")

# ============================================================
# 8. Save output
# ============================================================
text_block = (
    f"Molecule: {mol_id}\n"
    f"E_tddft prediction (eV): {pred_avg:.4f} ± {pred_err:.4f}\n"
    f"Avg time per fold: {(1000*avg_time):.3f} ms\n\n"
    f"Loading time: {t_load_end - t_load_start:.3f} s\n"
    f"Prediction time: {t_loop_end - t_loop_start:.3f} s\n"
    f"Total Script time: {t_loop_end - t_load_start:.3f} s\n"
)

save_full_output(mol_id, text_block, energy_pred_path)
save_prediction_values(f"{mol_id}_val", pred_avg, pred_err, vals_only_pred_path)

print("[INFO] Prediction saved successfully.\n")
