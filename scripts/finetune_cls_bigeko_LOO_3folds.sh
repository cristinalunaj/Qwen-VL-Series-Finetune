#!/bin/bash

# MODEL_NAME="Qwen/Qwen2-VL-7B-Instruct"
# MODEL_NAME="Qwen/Qwen2-VL-2B-Instruct"
# MODEL_NAME="Qwen/Qwen3.5-4B"
#MODEL_NAME="Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_NAME="Qwen/Qwen2.5-VL-3B-Instruct"

# If you want to set the min pixels and max pixels for Qwen3-VL, You should set as (N * 32 * 32)

#  loss_type should be one of "cross_entropy", "focal_loss", "class_balanced_cross_entropy", or "class_balanced_focal_loss".
# If you switch MODEL_NAME to a Qwen3.5 model, set `--disable_flash_attn2 True`.
# Flash Attention 2 raised CUDA errors for the Qwen3.5 series in local tests, so SDPA is the stable path for now.
export CUDA_LAUNCH_BLOCKING=1
export NCCL_DEBUG=INFO
export PYTHONPATH=src:$PYTHONPATH

## Only training the cls head, testing different poolings at the output of the scorer

POOLING_NAME="lastHidden" # lastHidden max avg timeLinearWeighedPool

for fold in {0..2}
do
  mkdir -p "/run/user/1000/gvfs/smb-share:server=137.250.171.20,share=datasets/BIGEKO/BIGEKO_EMOTIONS/TRAINED_MODELS/emotion_number/qwen_FT/qwen_v2/"$POOLING_NAME"/BIGEKO_fold_"$fold""

  deepspeed --num_gpus=1 /home/cristinalunaj/PycharmProjects/Qwen-VL-Series-Finetune/src/train/train_cls.py \
      --deepspeed /home/cristinalunaj/PycharmProjects/Qwen-VL-Series-Finetune/scripts/zero3.json \
      --model_id $MODEL_NAME \
      --data_path "/home/cristinalunaj/PycharmProjects/Qwen-VL-Series-Finetune/data/DATASETS/BIGEKO_EMOTIONS/BIGEKO_fold_"$fold"_train.json" \
      --image_folder "/run/user/1000/gvfs/smb-share:server=137.250.171.20,share=datasets/BIGEKO/BIGEKO_EMOTIONS/frames_of_videos_vocabulary_withemotions_yomma_cutted_256x256_faces" \
      --eval_path "/home/cristinalunaj/PycharmProjects/Qwen-VL-Series-Finetune/data/DATASETS/BIGEKO_EMOTIONS/BIGEKO_fold_"$fold"_test.json" \
      --eval_image_folder "/run/user/1000/gvfs/smb-share:server=137.250.171.20,share=datasets/BIGEKO/BIGEKO_EMOTIONS/frames_of_videos_vocabulary_withemotions_yomma_cutted_256x256_faces" \
      --freeze_llm True \
      --freeze_vision_tower True \
      --freeze_merger False \
      --bf16 True \
      --fp16 False \
      --loss_type "cross_entropy" \
      --num_labels 4 \
      --disable_flash_attn2 False \
      --output_dir "/run/user/1000/gvfs/smb-share:server=137.250.171.20,share=datasets/BIGEKO/BIGEKO_EMOTIONS/TRAINED_MODELS/emotion_number/qwen_FT/qwen_v2/"$POOLING_NAME"/BIGEKO_fold_"$fold"" \
      --num_train_epochs 3 \
      --per_device_train_batch_size 4 \
      --gradient_accumulation_steps 2 \
      --learning_rate 3e-5 \
      --head_lr 4e-5 \
      --vision_lr 6e-6 \
      --merger_lr 2e-5 \
      --weight_decay 0.02 \
      --warmup_ratio 0.05 \
      --max_grad_norm 1.0 \
      --lr_scheduler_type "cosine" \
      --logging_steps 1 \
      --tf32 True \
      --eval_strategy "epoch" \
      --load_best_model_at_end True \
      --metric_for_best_model "eval_f1" \
      --greater_is_better True \
      --gradient_checkpointing True \
      --report_to tensorboard \
      --lazy_preprocess True \
      --save_strategy "epoch" \
      --dataloader_num_workers 2 \
      --do_train \
      --pooling "$POOLING_NAME"
done