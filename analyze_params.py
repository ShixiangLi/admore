from transformers import T5Config
from peft import LoraConfig, get_peft_model
from models.t5_time_series import T5ForTimeSeries
import torch
import warnings
warnings.filterwarnings("ignore")

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def analyze():
    print(" Analyzing Parameter Count...")
    model_name = "t5-base"
    
    # 1. Standard LoRA
    print("Loading Standard LoRA...")
    config = T5Config.from_pretrained(model_name)
    model = T5ForTimeSeries.from_pretrained(model_name, ts_input_dim=28)
    lora_config_std = LoraConfig(
        r=8, 
        lora_alpha=32, 
        target_modules=["q", "v"], 
        use_tr=False,
        num_lora_experts=8
    )
    model_std = get_peft_model(model, lora_config_std)
    params_std = count_params(model_std)
    print(f"Standard LoRA (r=8) Params: {params_std:,}")

    print("\n--- Tensor Ring Sweep ---")
    print(f"{'Rank':<6} | {'Cores':<6} | {'Params':<12} | {'Reduction':<10}")
    print("-" * 45)
    
    configs_to_test = [
        (1, 2), (1, 3), (1, 4),
        (2, 2), (2, 3), (2, 4),
        (4, 2), (4, 3), (4, 4),
        (8, 2)
    ]
    
    for rank, cores in configs_to_test:
        try:
            model_sub = T5ForTimeSeries.from_pretrained(model_name, ts_input_dim=28)
            lora_config_tr = LoraConfig(
                r=8, # This is ignored for TR construction but kept for logic
                lora_alpha=32, 
                target_modules=["q", "v"], 
                use_tr=True,
                tr_rank=rank,
                tr_num_cores=cores,
                num_lora_experts=8
            )
            model_tr = get_peft_model(model_sub, lora_config_tr)
            params_tr = count_params(model_tr)
            
            diff = params_std - params_tr
            reduction = 1 - (params_tr / params_std)
            print(f"{rank:<6} | {cores:<6} | {params_tr:<12,} | {reduction:<10.2%}")
        except Exception as e:
            print(f"{rank:<6} | {cores:<6} | ERROR: {e}")

if __name__ == "__main__":
    analyze()
