Model files

This directory contains the ten fold-specific model archives, saved evaluation results, prediction plots, and model settings used by the ML prediction code.

For each fold, download fold_N.z01 and fold_N.zip into the same directory, keeping their filenames unchanged. Open fold_N.zip with 7-Zip or WinRAR and extract it. Each extracted fold_N folder must contain model.pt and scalers.pkl. Place fold_1 through fold_10 under the same parent directory and use that parent as MODEL_DIR when running one_mol_process_and_predict.py.

The results.csv file with the long model-run prefix records the fold identifier, validation correlation, validation RMSE, training RMSE, best epoch, and random seed. The values.pkl file stores additional saved values, while the PNG files, loss_plots.zip, and pred_plots.zip contain evaluation plots.

model_settings.sh records the model configuration and refers to the original training paths. It invokes net_cfg_save.py, which is not included in this repository. The homo_output name refers to the HOMO-based descriptor configuration; the prediction script outputs an excitation energy.

The fold evaluation results are separate from the random-3,000 and selected-8,000 benchmark results of the wider study.
