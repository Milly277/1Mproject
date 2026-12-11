# Saved model archives and evaluation outputs

This directory stores model assets used by the single-molecule prediction code in the [parent directory](../README.md).

The directory name `homo_output` and the `_homo` run-name suffix refer to the HOMO-based descriptor configuration. The inference entry point reads the first ZINDO excitation energy and returns a TDDFT-level excitation-energy prediction; the directory name alone should not be interpreted as a HOMO-energy prediction target.

## Files

| Files | Description |
|---|---|
| `fold_N.z01` and `fold_N.zip` | Split ZIP archive parts for folds N = 1–10. Each fold needs to be restored before inference. |
| `G_bs32_BN_wRes_4msgs_gelu512gnn_gelu512_256_32dense_homo_results.csv` | Saved ten-fold evaluation table. |
| `G_bs32_BN_wRes_4msgs_gelu512gnn_gelu512_256_32dense_homo_values.pkl` | Serialized saved values; its internal schema has not been inspected for this documentation. It is not the per-fold `scalers.pkl` expected by inference. |
| `9506_test_pred_plot_*.png` | Two saved prediction comparison plots. Filenames are retained as supplied. |
| `loss_plots.zip`, `pred_plots.zip` | Archived loss and prediction plots. |
| `model_settings.sh` | Slurm shell script recording a model configuration and invoking `net_cfg_save.py`. The referenced Python script and training data are not included. |

## Restore a fold

1. Download both `fold_N.z01` and `fold_N.zip` into the same local directory. Download the actual binary files, not GitHub HTML preview pages.
2. Keep their filenames unchanged.
3. Open `fold_N.zip` with a split-ZIP-capable tool such as 7-Zip or WinRAR and extract it. The `.z01` file is a companion volume, not an independent archive.
4. Check the extracted paths. The prediction script expects the following files relative to the model directory:

| Fold | Required weights | Required scalers |
|---|---|---|
| 1 | `fold_1/model.pt` | `fold_1/scalers.pkl` |
| 2 | `fold_2/model.pt` | `fold_2/scalers.pkl` |
| 3 | `fold_3/model.pt` | `fold_3/scalers.pkl` |
| 4 | `fold_4/model.pt` | `fold_4/scalers.pkl` |
| 5 | `fold_5/model.pt` | `fold_5/scalers.pkl` |
| 6 | `fold_6/model.pt` | `fold_6/scalers.pkl` |
| 7 | `fold_7/model.pt` | `fold_7/scalers.pkl` |
| 8 | `fold_8/model.pt` | `fold_8/scalers.pkl` |
| 9 | `fold_9/model.pt` | `fold_9/scalers.pkl` |
| 10 | `fold_10/model.pt` | `fold_10/scalers.pkl` |

Pass the parent of these ten fold directories as `MODEL_DIR` to `one_mol_process_and_predict.py`. Avoid accidentally creating an extra nesting level when extracting.

## Archive availability

**The committed `fold_3.z01` and `fold_3.zip` are each only 2 bytes. They cannot contain a valid model archive and need to be re-uploaded.** Until both are replaced and all ten extracted folds are available, the supplied inference script cannot complete.

For the other folds, each `.z01` is 20 MiB and each `.zip` is approximately 16.3 MiB in the snapshot inspected. Their sizes alone do not establish archive integrity or confirm that the required scalers are present. The archives were not extracted or evaluated during this documentation update.

## Evaluation CSV

The results CSV has one row per fold, with these columns:

| Column | Meaning |
|---|---|
| `k_fold` | Fold identifier; rows are not stored in numerical fold order. |
| `val_r` | Recorded validation correlation coefficient. |
| `val_rmse` | Recorded validation root mean squared error. |
| `train_rmse` | Recorded training root mean squared error. |
| `best_epoch` | Saved best-epoch index. |
| `seed` | Recorded random seed. |

These are saved model evaluation results. They should not be presented as the random-3,000 or selected-8,000 benchmark results of the wider molecular discovery study without establishing the corresponding dataset and evaluation protocol.

## Configuration record

`model_settings.sh` records ten folds, 800 epochs, batch size 32, learning rate 0.0001, 512 hidden graph channels, and residual use. Its paths, Conda environment, training dataset, and fold-index file refer to the original computing environment.

The script invokes `net_cfg_save.py`; it does not provide a complete training pipeline in this repository. For the current inference configuration and feature-order differences, see [ML/README.md](../README.md).
