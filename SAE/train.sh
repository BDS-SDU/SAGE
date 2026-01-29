                                                                                                                                                                           
export SAE_MODEL_NAME="codellama-7b"                                                                                                                                                           
export SAE_HIDDEN_STATE_BASE=""  # Modify to the actual path                                                                                                                   
export SAE_RESULT_BASE=""                                                                                                                                     
                                                                                                                                                                                 
CUDA_VISIBLE_DEVICES=2 python /home/shanzy/SAGE_new/SAGE/SAE/run_multitask_experiment.py \
--dataset bigvul \
--pooling lasttoken \
--layers all \
--beta_list 0 \
--gamma_list 0.5 \
--l0_coef_list 1 \
--alpha 1.0 \
--expansion_factor 8 \
--epochs 10 \
--learning_rate 1e-4 \
--batch_size 256 \
--seed 42           