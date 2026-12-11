#!/bin/bash
#SBATCH -J MANYMOLECULES
#SBATCH -p troisi,nodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00
#SBATCH -o /mnt/fastscratch/users/zhiminwu/BoxBr/Working_Folder/%x/slurm_output/submit-%j.out
#SBATCH -e /mnt/fastscratch/users/zhiminwu/BoxBr/Working_Folder/%x/slurm_output/submit-%j.err
LISTNAME="$SLURM_JOB_NAME"
mkdir -p "/mnt/fastscratch/users/zhiminwu/BoxBr/Working_Folder/${LISTNAME}" "/mnt/fastscratch/users/zhiminwu/BoxBr/Working_Folder/${LISTNAME}/slurm_output"
CSV_FILE="/mnt/fastscratch/users/zhiminwu/BoxBr/Working_Folder/${LISTNAME}/${LISTNAME}_Data.csv"
echo "MOL_NAME,SMILES,PM7_STATUS,ZINDO_STATUS,HOMO (eV),LUMO (eV),Gap (eV),S1_Energy,S1_f,S2_Energy,S2_f,S3_Energy,S3_f,ML,Range,Obabel_time,PM7_time,ZINDO_time,fchk_time,Multiwfn_time,ML_time,Total_time(S),Atoms" > "$CSV_FILE"
module purge #Environment setting
module load gaussian/16 openbabel/3.1.1-gcc14.2.0 #Will use gaussian and openbabel
source /mnt/scratch/users/zhiminwu/miniconda3/etc/profile.d/conda.sh #Load conda
conda activate dml-minimal #Active conda environment
export OMP_NUM_THREADS=1 #Gaussian use 1 CPUs
source $g16root/g16/bsd/g16.profile #Gaussian profile
export GAUSS_SCRDIR=${TMPDIR:-/tmp} #Gaussian scratch
cp /mnt/fastscratch/users/zhiminwu/BoxBr/ALLLIST/${LISTNAME}.smi /mnt/fastscratch/users/zhiminwu/BoxBr/Working_Folder/${LISTNAME}
SMI_FILE="/mnt/fastscratch/users/zhiminwu/BoxBr/Working_Folder/${LISTNAME}/${LISTNAME}.smi" #Input .smi file
while read -r LINE; do
    LINE=$(echo "$LINE" | tr -d '\r')
	SMILES=$(echo "$LINE" | awk '{print $1}')
    MOL_NAME=$(echo "$LINE" | awk '{print $2}') #Get molecules' name
    MOL_DIR="/mnt/fastscratch/users/zhiminwu/BoxBr/Working_Folder/${LISTNAME}/${MOL_NAME}"
    mkdir -p "$MOL_DIR" #Create storage folders for each molecule
	echo "$SMILES $MOL_NAME" > "${MOL_DIR}/${MOL_NAME}.smi" #Split SMILES to each molecule's .smi
	cd "$MOL_DIR" 
    obabel -ismi "${MOL_NAME}.smi" -oxyz -O "${MOL_NAME}_input.xyz" -h --gen3d
    obabel -ixyz "${MOL_NAME}_input.xyz" -oxyz -O "${MOL_NAME}_conf.xyz" --conformer --nconf 5 --score energy --writeconformers --ff MMFF94
    obminimize -ff MMFF94 -ixyz "${MOL_NAME}_conf.xyz" -oxyz > "${MOL_NAME}_min_conf.xyz"
    obabel -ixyz "${MOL_NAME}_min_conf.xyz" -oxyz -O "${MOL_NAME}_ene_conf.xyz" --energy --append "Energy"
    awk '/^[0-9]+$/{nat=$1;getline;name=$1;energy=$2+0;bs=NR-1;
          if(!seen||energy<min){min=energy;best=bs;bestname=name;seen=1}}
         {buf[NR]=$0}
         END{print nat;print bestname,min;for(i=best+2;i<=best+1+nat;i++)print buf[i]}' \
    "${MOL_NAME}_ene_conf.xyz" > "${MOL_NAME}.xyz"
    bash "/mnt/fastscratch/users/zhiminwu/BoxBr/PM7/pm7_com.sh" #Use pm7 input template to produce pm7.com
    g16 < "${MOL_NAME}_pm7.com" > "${MOL_NAME}_pm7.log" #Calculate PM7
    bash "/mnt/fastscratch/users/zhiminwu/BoxBr/ZINDO/ZINDO_inp.sh" "${MOL_DIR}" "${MOL_NAME}" #Use ZINDO template to produce ZINDO.inp
    g16 < "${MOL_NAME}_zindo.inp" > "${MOL_NAME}_zindo.log" #Calculate ZINDO
    formchk "${MOL_NAME}_zindo.chk" "${MOL_NAME}_zindo.fchk" #Obtain ZINDO.fchk
    bash "/mnt/fastscratch/users/zhiminwu/BoxBr/Multiwfn/Multiwfn.sh" "${MOL_NAME}" #Perform Multiwfn analysis
    "/mnt/scratch/users/zhiminwu/miniconda3/envs/dml-minimal/bin/python" "/mnt/fastscratch/users/zhiminwu/BoxBr/ML/one_mol_process_and_predict.py"\
        "${MOL_DIR}" "${MOL_NAME}" "${MOL_DIR}" "${MOL_DIR}" "/mnt/fastscratch/users/zhiminwu/BoxBr/ML/homo_output" "${MOL_DIR}" #Call the ML model and input parameters
    "/mnt/scratch/users/zhiminwu/miniconda3/envs/dml-minimal/bin/python" "/mnt/fastscratch/users/zhiminwu/BoxBr/Data/Data_time_HOLU.py"\
        "${MOL_DIR}" "${MOL_NAME}" "${CSV_FILE}" #Extract the data and put it into a CSV file
    rm -f *.smi *.xyz *.chk *.com *_pm7.log *.inp *.out *.txt #Delete the middle files
	#rm -f *.chk *.fchk
done < "$SMI_FILE"