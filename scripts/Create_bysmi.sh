#!/bin/bash

TEMPLATE="MANYMOLECULES.sh"
OUTDIR="Submit_Script"
SMI_DIR="/mnt/fastscratch/users/zhiminwu/BoxBr/ALLLIST"
LIST_FILE="${OUTDIR}/Script_List_id"

mkdir -p "$OUTDIR"

: > "$LIST_FILE"

for smi in "${SMI_DIR}"/*.smi; do
    smi_base=$(basename "$smi" .smi)

    suffix=${smi_base#List_}

    NEW_SCRIPT="MANYMOLECULES_${suffix}.sh"
    NEW_JOBNAME="${smi_base}"

    sed "2s/^#SBATCH -J .*/#SBATCH -J ${NEW_JOBNAME}/" "$TEMPLATE" \
    > "${OUTDIR}/${NEW_SCRIPT}"

    chmod +x "${OUTDIR}/${NEW_SCRIPT}"
	
	echo "${NEW_SCRIPT}" >> "$LIST_FILE"
done
