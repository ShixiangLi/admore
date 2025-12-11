
@echo off
setlocal enabledelayedexpansion

REM 禁用 NCCL
set NCCL_P2P_DISABLE=1
set NCCL_IB_DISABLE=1

REM 输出目录
set output_model=..\save\MoRE_TS

REM 创建文件夹
if not exist "%output_model%" (
    mkdir "%output_model%"
)

REM 运行训练（使用 finetune_ts.py）
python ../finetune_ts.py ^
    --model_name_or_path t5-base ^
    --tasks cwru xjtu-sy psm ^
    --max_length 128 ^
    --use_lora True ^
    --lora_rank 8 ^
    --lora_alpha 32 ^
    --num_lora_experts 8 ^
    --use_tr True ^
    --tr_rank 4 ^
    --tr_num_cores 4 ^
    --target_modules q k v o wi wo ^
    --output_dir "%output_model%" ^
    --eval_strategy steps ^
    --eval_steps 2000 ^
    --save_steps 4000 ^
    --save_total_limit 10000 ^
    --epochs 5 ^
    --num_train_epochs 10 ^
    --per_device_train_batch_size 32 ^
    --per_device_eval_batch_size 256 ^
    --gradient_accumulation_steps 1 ^
    --learning_rate 3e-4 ^
    --weight_decay 0.01 ^
    --warmup_steps 500 ^
    --logging_dir "%output_model%\logs" ^
    --logging_steps 100 ^
    --load_best_model_at_end True ^
    --dataloader_num_workers 0 ^
    --seed 2023 ^
    --ts_input_dim 28 ^
    --save_safetensors False ^
    > "%output_model%\train.log" 2>&1

echo Training done.
pause
