# Batch calculation scripts

This directory contains the SMILES → PM7 → ZINDO → ML workflow and its Slurm submission utilities.

## Files and helper archives

| File or directory | Purpose |
|---|---|
| `List.sh` | Split a headerless input SMILES file into lists of 1,000 lines, named `List_BoxBr_0001.smi`, etc. |
| `Create_bysmi.sh` | Generate one job script per SMILES list from `MANYMOLECULES.sh`; write the script names to `Submit_Script/Script_List_id`. |
| `Submit_Day1.sh` | Submit a selected range of entries from that list using `sbatch`; the supplied range is entries 1–200. |
| `MANYMOLECULES.sh` | Execute structure generation, PM7, ZINDO, descriptor analysis, ML prediction, and CSV extraction sequentially for each molecule in one list. |
| `PM7.zip` | Contains `PM7/pm7_com.sh`, which builds a Gaussian PM7 optimization input from an XYZ file. |
| `ZINDO.zip` | Contains `ZINDO_inp.sh`, `pm7_log_to_zindo_inp.py`, and `ZINDO_inp_template.txt` under `ZINDO/`. |
| `Multiwfn.zip` | Contains `Multiwfn/Multiwfn.sh`, which runs hole/electron analysis and formats the atomic contributions. |
| `Data.zip` | Contains `Data/Data_time_HOLU.py`, which appends properties, status, and timing information to the batch CSV. This archive contains an extraction script, not the full molecular dataset. |
| [ML/](ML/README.md) | Prediction code, preprocessing utilities, and saved model assets. |
| `ZIP.sh` | Create one `.tar.gz` archive per entry in `Working_Folder/`, saving the archives under `RESULT/`. |

## Input

Supply a plain-text, headerless `.smi` file. Each line must contain a SMILES string and a unique molecule identifier separated by whitespace:

```text
c1ccccc1 MOL_000001
Cc1ccccc1 MOL_000002
```

The batch script reads the first field as SMILES and the second as the identifier. Use identifiers suitable for filenames and avoid spaces in paths.

## Preparation

1. Extract the four helper archives in this directory:
   ```bash
   unzip PM7.zip
   unzip ZINDO.zip
   unzip Multiwfn.zip
   unzip Data.zip
   ```
   These archives already include their top-level directory names.
2. Restore all model folds as described in [ML/homo_output/README.md](ML/homo_output/README.md).
3. Edit the project paths in `List.sh`, `Create_bysmi.sh`, `MANYMOLECULES.sh`, and the extracted `ZINDO/ZINDO_inp.sh`. The current paths refer to a user-specific `BoxBr` working directory.
4. Adapt the Gaussian/Open Babel/Multiwfn module names, Gaussian profile setup, Conda activation, and Python executable paths.
5. Review the Slurm partition, wall time, CPU allocation, scratch location, and log destinations. Create the configured Slurm log directories before submission; the job's own `mkdir` commands execute only after Slurm starts the job.
6. Convert Windows CRLF line endings to Unix LF where needed before using Bash or `sbatch`.

The PM7 helper uses `#p opt=(Loose) PM7`; the ZINDO template uses `#n ZINDO sp IOP(5/33=1) pop=full nosymm`. Both currently set charge/multiplicity to `0 1`. Review these assumptions for your input molecules.

## Running

From the configured working directory, after editing the settings:

```bash
bash List.sh
bash Create_bysmi.sh
```

Inspect a generated job script and submit one list first, for example:

```bash
sbatch Submit_Script/MANYMOLECULES_BoxBr_0001.sh
```

For batch submission, set `START` and `END` in `Submit_Day1.sh` and run:

```bash
bash Submit_Day1.sh
```

The range refers to line numbers in `Script_List_id`. Each generated job requests one CPU and processes its molecules sequentially. Check the list order and job count before submitting.

## Outputs

Each list has a working directory containing per-molecule subdirectories and a `<LISTNAME>_Data.csv` summary.

| CSV columns | Meaning |
|---|---|
| `MOL_NAME`, `SMILES` | Input identifier and SMILES. |
| `PM7_STATUS`, `ZINDO_STATUS` | Parsed Gaussian termination status; missing or abnormal calculations need inspection. |
| `HOMO (eV)`, `LUMO (eV)`, `Gap (eV)` | Orbital energies extracted from the ZINDO log and their difference, in eV. |
| `S1_Energy`, `S2_Energy`, `S3_Energy` | Energies of excited states 1–3 as parsed from the ZINDO log, in eV. |
| `S1_f`, `S2_f`, `S3_f` | Corresponding dimensionless oscillator strengths. |
| `ML` | Mean predicted TDDFT-level excitation energy across the ten models, in eV. |
| `Range` | Population standard deviation of the ten predictions, in eV; not the maximum-minus-minimum range. |
| `Obabel_time`, `PM7_time`, `ZINDO_time`, `fchk_time`, `Multiwfn_time`, `ML_time` | Stage timing fields. Some are file timestamp differences and others are parsed elapsed times; formats differ. |
| `Total_time(S)`, `Atoms` | Timestamp-based total time in seconds and the XYZ atom count. |

Blank fields can indicate missing files or failed parsing. Check the Gaussian and Slurm logs rather than treating an incomplete row as a successful calculation.

## File retention and archiving

The final `rm -f` in `MANYMOLECULES.sh` removes SMILES, XYZ, checkpoint, Gaussian input, PM7 log, Multiwfn output, and prediction text files from each molecule's directory. The ZINDO log and formatted checkpoint are not matched by that cleanup command. Adjust the cleanup line before running if you need the intermediates for diagnosis or reproducibility.

After confirming the calculations have finished, run `bash ZIP.sh` from the directory containing `Working_Folder/`. Despite its name, it uses `tar -czf`, runs serially, and produces gzip-compressed tar archives.
