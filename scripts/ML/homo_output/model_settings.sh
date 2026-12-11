#!/bin/bash -l
#SBATCH -D ./
#SBATCH --export=ALL
#SBATCH -p troisi,nodes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=12:00:00    #1-00:00:00
#SBATCH -J train_fold
#SBATCH -o job_outputs/G_bs32_BN_wRes_4msgs_gelu512gnn_gelu512_256_32dense_homo_settings_saver.%u.%N.%j.out
#SBATCH --time=12:00:00

export OMP_NUM_THREADS=$SLURM_NTASKS
module purge
conda activate dml-main
export MPLBACKEND='Agg'

kfold_iter=10
main_dir=/mnt/fastscratch/users/acoxson/dml_scripts/descriptors/sept25_descriptors_nonnitro/
save_dir=/mnt/fastscratch/users/acoxson/dml_scripts/net_training/sept25_reruns/saved_models/
run_name=G_bs32_BN_wRes_4msgs_gelu512gnn_gelu512_256_32dense_homo
dataset_name=pre-processed_trainset_7602_unique.pkl
fold_indices_file=10_kfold_indices_trainset_7602_mol.pkl
extra_feat_cols=[44,45,46,47]
mode="['gnn_E_homo_rdf_joint_dense','lumo','None'][0]"
model_variant=AttentiveFP_zindo_rdf_joint_dense_G
epochs=800
batch_size=32
lr=0.0001
activ_str="nn.GELU()"
lr_cyc_start=200
add_residual="True"
gnn_cfg="{'gnn_in_channels': 45,         'gnn_hidden_channels': 512,         'gnn_out_channels': 512,         'gnn_num_layers': 4,         'gnn_num_timesteps': 4,         'gnn_edge_dim': 10,         'gnn_dropout':0.2,         'gnn_activation':nn.GELU()}"
gnn_dense_cfg="{'input_dim':gnn_cfg['gnn_hidden_channels'],          'neurons': [256],          'activations':[None],          'dropout':[0.0],          'use_BatchNorm':False}"
dense_zindo_cfg="None"
dense_fp_cfg="None"
dense_joint_cfg="None"
dense_final_cfg="{'input_dim':256+726+1,                       'target_output_dim': 1,            'neurons': [512,256,32],                'activations':[activ]*3,                 'dropout':[0.2, 0.2, 0.2],               'use_BatchNorm':True                   }"


python_arguments=(
  "$kfold_iter"
  "$main_dir"
  "$save_dir"
  "$run_name"
  "$dataset_name"
  "$fold_indices_file"
  "$extra_feat_cols"
  "$mode"
  "$model_variant"
  "$epochs"
  "$batch_size"
  "$activ_str"
  "$lr"
  "$lr_cyc_start"
  "$add_residual"
  "$gnn_cfg"
  "$gnn_dense_cfg"
  "$dense_zindo_cfg"
  "$dense_fp_cfg"
  "$dense_joint_cfg"
  "$dense_final_cfg"
)


echo =========================================================   
echo SLURM job: submitted  date = `date`      
date_start=`date +%s`

echo -------------  
echo Job output begins                                           
echo -----------------                                           
echo

hostname

echo "---------------------------------"
echo " "
echo "Job id: ${SLURM_JOBID}."
echo "Job name: ${SLURM_JOB_NAME}"
echo "Job submitted from:${SLURM_SUBMIT_DIR}"
echo " Using ${SLURM_JOB_NUM_NODES} node(s): ${SLURM_JOB_NODELIST}"
echo "Job name                     : $SLURM_JOB_NAME"
echo "Job ID                       : $SLURM_JOB_ID"
echo "Job user                     : $SLURM_JOB_USER"
echo "Job array index              : $SLURM_ARRAY_TASK_ID"
echo "Submit directory             : $SLURM_SUBMIT_DIR"
echo "Temporary directory          : $TMPDIR"
echo "Submit host                  : $SLURM_SUBMIT_HOST"
echo "Queue/Partition name         : $SLURM_JOB_PARTITION"
echo "Node list                    : $SLURM_JOB_NODELIST"
echo "Hostname of 1st node         : $HOSTNAME"
echo "Number of nodes allocated    : $SLURM_JOB_NUM_NODES or $SLURM_NNODES"
echo "Number of processes          : $SLURM_NTASKS"
echo "Number of processes per node : $SLURM_TASKS_PER_NODE"
echo "Requested tasks per node     : $SLURM_NTASKS_PER_NODE"
echo "Requested CPUs per task      : $SLURM_CPUS_PER_TASK"
echo "Scheduling priority          : $SLURM_PRIO_PROCESS"
date
echo " "
echo "---------------------------------"

python net_cfg_save.py "${python_arguments[@]}"

echo " "
echo "Done!"
date
echo " "
echo "---------------------------------"
# the ret flag is the return code, so you can spot easily if your code failed.
ret=$?

echo   
echo ---------------                                           
echo Job output ends                                           
date_end=`date +%s`
seconds=$((date_end-date_start))
minutes=$((seconds/60))
seconds=$((seconds-60*minutes))
hours=$((minutes/60))
minutes=$((minutes-60*hours))
echo =========================================================   
echo SLURM job: finished   date = `date`   
echo Total run time : $hours Hours $minutes Minutes $seconds Seconds
echo =========================================================   
exit $ret
