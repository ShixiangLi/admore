from transformers import T5Config
from peft import LoraConfig, get_peft_model
from models.t5_time_series import T5ForTimeSeries
import torch
import warnings
warnings.filterwarnings("ignore")

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def analyze():
    print(" Analyzing Parameter Count for Various LoRA Configurations...")
    model_name = "t5-base"
    
    # Common Settings
    base_r = 8
    target_modules = ["q", "k", "v", "o", "wi", "wo"]
    num_experts = 8
    
    # Load base model structure
    def get_base_model():
        return T5ForTimeSeries.from_pretrained(model_name, ts_input_dim=28)

    results = []

    # Helper to create config with custom attributes
    def create_custom_config(**kwargs):
        # Extract standard args
        standard_args = {k: v for k, v in kwargs.items() if k in ["r", "lora_alpha", "target_modules", "lora_dropout", "bias", "task_type", "modules_to_save"]}
        # Extract custom args
        custom_args = {k: v for k, v in kwargs.items() if k not in standard_args}
        
        config = LoraConfig(**standard_args)
        
        # Inject custom attributes expected by our custom layer code
        for k, v in custom_args.items():
            setattr(config, k, v)
            
        return config

    # 1. Standard LoRA (Baseline)
    config_std = create_custom_config(
        r=base_r, 
        lora_alpha=32, 
        target_modules=target_modules, 
        use_tr=False,
        use_rank=False,
        num_lora_experts=1 
    )
    model_std = get_peft_model(get_base_model(), config_std)
    params_std = count_params(model_std)
    results.append(("Standard LoRA", params_std))
    print(f"Standard LoRA (r={base_r}): {params_std:,}")

    # 2. Multi-Expert LoRA
    config_me = create_custom_config(
        r=base_r, 
        lora_alpha=32, 
        target_modules=target_modules, 
        use_tr=False,
        use_rank=False,
        num_lora_experts=num_experts
    )
    model_me = get_peft_model(get_base_model(), config_me)
    params_me = count_params(model_me)
    results.append(("Multi-Expert LoRA", params_me))

    # 3. Multi-Rank Expert LoRA (Dynamic Rank)
    # User Definition: "Same parameters as standard LoRa, with each expert corresponding to a different rank."
    # So we use r=base_r (8), but sliced dynamically.
    config_mre = create_custom_config(
        r=base_r, 
        lora_alpha=32, 
        target_modules=target_modules, 
        use_tr=False,
        use_rank=True, 
        num_lora_experts=num_experts
    )
    model_mre = get_peft_model(get_base_model(), config_mre)
    params_mre = count_params(model_mre)
    results.append(("Multi-Rank Expert LoRA", params_mre))

    # 4. Standard Tensor Ring LoRA
    tr_rank_val = 4
    tr_cores_val = 4
    config_tr = create_custom_config(
        r=8, 
        lora_alpha=32, 
        target_modules=target_modules, 
        use_tr=True,
        tr_rank=tr_rank_val,
        tr_num_cores=tr_cores_val,
        use_rank=False,
        num_lora_experts=1 
    )
    model_tr = get_peft_model(get_base_model(), config_tr)
    params_tr = count_params(model_tr)
    results.append(("Standard TR-LoRA", params_tr))
    
    # 5. Multi-Rank Tensor Ring LoRA
    # User Definition: "Smallest possible... matrix size further reduced"
    # TR Rank 4, Cores 4, but with Dynamic Slicing enabled.
    # Should be similar to Standard TR-LoRA in params, but capable of expert behavior.
    config_mrtr = create_custom_config(
        r=8, 
        lora_alpha=32, 
        target_modules=target_modules, 
        use_tr=True, 
        tr_rank=tr_rank_val, # Keep same compact rank
        tr_num_cores=tr_cores_val,
        use_rank=True,
        num_lora_experts=num_experts
    )
    model_mrtr = get_peft_model(get_base_model(), config_mrtr)
    params_mrtr = count_params(model_mrtr)
    results.append(("Multi-Rank TR-LoRA", params_mrtr))


    output_lines = []
    output_lines.append("\n" + "="*85)
    header = f"{'Configuration':<25} | {'Params':<12} | {'vs Standard':<12} | {'Compression':<12}"
    output_lines.append(header)
    output_lines.append("-" * 85)
    
    print("\n" + "="*85)
    print(header)
    print("-" * 85)
    
    base_params = params_std
    
    for name, params in results:
        ratio = params / base_params
        compression = (1 - ratio) * 100
        
        ratio_str = f"{ratio:.2f}x"
        if compression > 0:
            comp_str = f"-{compression:.1f}%"
        else:
            comp_str = f"+{-compression:.1f}%" # Negative compression = increase
            
        line = f"{name:<25} | {params:<12,} | {ratio_str:<12} | {comp_str:<12}"
        print(line)
        output_lines.append(line)
    output_lines.append("="*85)
    print("="*85)
    return results, output_lines

def analyze_tr_sweep():
    output_lines = []
    output_lines.append("\n" + "="*85)
    output_lines.append(" TENSOR RING SWEEP ANALYSIS")
    output_lines.append("="*85)
    
    model_name = "t5-base"
    base_r = 8
    target_modules = ["q", "k", "v", "o", "wi", "wo"]
    
    # helper
    def get_base_model():
        return T5ForTimeSeries.from_pretrained(model_name, ts_input_dim=28)
    
    def count_params(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def create_custom_config(**kwargs):
        standard_args = {k: v for k, v in kwargs.items() if k in ["r", "lora_alpha", "target_modules", "lora_dropout", "bias", "task_type", "modules_to_save"]}
        custom_args = {k: v for k, v in kwargs.items() if k not in standard_args}
        config = LoraConfig(**standard_args)
        for k, v in custom_args.items():
            setattr(config, k, v)
        return config

    # Measure Standard LoRA Baseline first for reference
    config_std = create_custom_config(
        r=base_r, 
        lora_alpha=32, 
        target_modules=target_modules, 
        use_tr=False,
        use_rank=False,
        num_lora_experts=1 
    )
    model_std = get_peft_model(get_base_model(), config_std)
    params_std = count_params(model_std)
    
    # Sweep Grid
    ranks = [3, 4, 5]
    cores_list = [3, 4] # Common core decompositions
    
    header = f"{'TR Rank':<10} | {'Cores':<10} | {'Params':<15} | {'Compression':<15}"
    output_lines.append(header)
    output_lines.append("-" * 60)
    print(header)
    print("-" * 60)
    
    for rank in ranks:
        for cores in cores_list:
            try:
                # Standard TR-LoRA config for this sweep point
                config_tr = create_custom_config(
                    r=8, # Placeholder
                    lora_alpha=32, 
                    target_modules=target_modules, 
                    use_tr=True,
                    tr_rank=rank,
                    tr_num_cores=cores,
                    use_rank=False,
                    num_lora_experts=1 
                )
                model_tr = get_peft_model(get_base_model(), config_tr)
                params_tr = count_params(model_tr)
                
                ratio = params_tr / params_std
                compression = (1 - ratio) * 100
                if compression > 0:
                    comp_str = f"-{compression:.2f}%"
                else:
                    comp_str = f"+{-compression:.2f}%"
                    
                line = f"{rank:<10} | {cores:<10} | {params_tr:<15,} | {comp_str:<15}"
                print(line)
                output_lines.append(line)
            except Exception as e:
                err_line = f"{rank:<10} | {cores:<10} | ERROR: {str(e)[:20]}"
                print(err_line)
                output_lines.append(err_line)

    return output_lines

if __name__ == "__main__":
    lines1, text_lines1 = analyze()
    text_lines2 = analyze_tr_sweep()
    
    full_report = text_lines1 + ["\n\n"] + text_lines2
    
    with open("compression_analysis_results.txt", "w", encoding='utf-8') as f:
        f.write("\n".join(full_report))
    
    print("\nCombined analysis results saved to compression_analysis_results.txt")
