@echo off
setlocal enabledelayedexpansion

REM 禁用 NCCL
set NCCL_P2P_DISABLE=1
set NCCL_IB_DISABLE=1

REM 输出目录
set output_model=..\save\MoRE

REM 创建文件夹
if not exist "%output_model%" (
    mkdir "%output_model%"
)

REM 运行训练（去掉 deepspeed，改为 python）
python ../finetune.py ^
    --model_name_or_path t5-base ^
    --tasks cola mnli mrpc qnli qqp rte sst2 stsb ^
    --max_length 128 ^
    --use_lora True ^
    --lora_rank 8 ^
    --lora_alpha 32 ^
    --target_modules q k v o wi wo ^
    --output_dir "%output_model%" ^
    --eval_strategy steps ^
    --eval_steps 1000 ^
    --save_steps 1000 ^
    --save_total_limit 10000 ^
    --epochs 5 ^
    --num_train_epochs 1 ^
    --per_device_train_batch_size 32 ^
    --per_device_eval_batch_size 256 ^
    --gradient_accumulation_steps 1 ^
    --learning_rate 3e-4 ^
    --weight_decay 0.01 ^
    --warmup_steps 500 ^
    --logging_dir "%output_model%\logs" ^
    --logging_steps 100 ^
    --load_best_model_at_end True ^
    --dataloader_num_workers 12 ^
    --seed 2023 ^
    > "%output_model%\train.log" 2>&1

echo Training done.
pause
