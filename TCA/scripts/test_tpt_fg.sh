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
run_type=tpt

if [ "$arch" == "ViT-B/16" ]; then
	output_file="Training_Runs/TPT_output_arch_VIT_dataset_${testsets}.txt"
else
	output_file="Training_Runs/TPT_output_arch_RN_dataset_${testsets}.txt"
fi

python ./tpt_classification.py ${data_root} --test_sets ${testsets} \
-a ${arch} -b ${bs} --gpu 0 \
--tpt --ctx_init ${ctx_init} --run_type ${run_type} --alpha 0 --beta 0 --num_attributes 0 --multi_gpu > "$output_file"
