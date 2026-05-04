#!/bin/bash
if [ "$1" == "Caltech101" ]; then
    data_root='/15tb_scratch_data/ramya/datasets/Caltech101'
elif [ "$1" == "Pets" ]; then
    data_root='/15tb_scratch_data/ramya/datasets/OxfordPets'
elif [ "$1" == "eurosat" ]; then
    data_root='/15tb_scratch_data/ramya/datasets/eurosat'
elif [ "$1" == "SUN397" ]; then
    data_root='/15tb_scratch_data/ramya/datasets/SUN397'
elif [ "$1" == "UCF101" ]; then
    data_root='/15tb_scratch_data/ramya/datasets/UCF101'
elif [ "$1" == "Aircraft" ]; then
    data_root='/home/aditya/tpt_tca_orig/TCA_PromptWithoutPanic/TCA/data/'
else
    data_root='/15tb_scratch_data/ramya/datasets'
fi

testsets=$1
arch=ViT-B/16
bs=64
ctx_init=a_photo_of_a
run_type=tpt_ctpt
lambda_term=50.0

if [ "$arch" == "ViT-B/16" ]; then
	output_file="Training_Runs/CTPT_output_lambda_${lambda_term}_arch_VIT_dataset_${testsets}.txt"
else
	output_file="Training_Runs/CTPT_output_lambda_${lambda_term}_arch_RN_dataset_${testsets}.txt"
fi

python ./tpt_classification.py ${data_root} --test_sets ${testsets} \
-a ${arch} -b ${bs} --gpu 0 \
--tpt --ctx_init ${ctx_init} --run_type ${run_type} --lambda_term ${lambda_term} --multi_gpu > "$output_file"
