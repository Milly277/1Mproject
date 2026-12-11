Calculation scripts

This directory contains the batch workflow for converting molecular SMILES into PM7-optimized structures, ZINDO results, molecular descriptors, and ML predictions of TDDFT-level excitation energies.

List.sh splits a headerless SMILES file into lists of 1,000 molecules. Each input line must contain a SMILES string followed by a unique molecule identifier. Create_bysmi.sh generates a Slurm job script for each list using MANYMOLECULES.sh. Submit_Day1.sh submits the selected range of jobs.

Before running, extract PM7.zip, ZINDO.zip, Multiwfn.zip, and Data.zip in this directory. These contain the calculation helpers and result-extraction script. Restore the ten model folders in ML/homo_output, and update all working paths, software modules, Conda environments, Python executable paths, and Slurm settings for your system. Create the configured Slurm log directories before submitting jobs.

Run bash List.sh and then bash Create_bysmi.sh. Check a generated job script before submitting it with sbatch. For batch submission, adjust START and END in Submit_Day1.sh and run bash Submit_Day1.sh.

Each job processes its molecules sequentially and creates a CSV containing molecule identifiers, SMILES, calculation status, orbital energies, excited-state energies, oscillator strengths, ML predictions, and timing information. ML is the mean prediction across ten models, and Range is their standard deviation, both in eV.

MANYMOLECULES.sh deletes intermediate files after data extraction. Adjust its cleanup command if these files need to be retained. After calculations finish, bash ZIP.sh archives the contents of Working_Folder into separate .tar.gz files under RESULT.
