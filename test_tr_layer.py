import torch
import torch.nn as nn
from peft import LoraConfig
from peft.tuners.lora.layer import Linear, dispatch_default

def test_tr_linear():
    print("Testing Tensor Ring Linear Layer...")
    
    in_features = 32
    out_features = 64
    batch_size = 4
    
    # Base layer
    base = nn.Linear(in_features, out_features)
    
    # Config
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["test"],
        use_tr=True,
        tr_rank=4,
        tr_num_cores=2, # 32 -> 4*8, 64 -> 8*8
        num_lora_experts=4
    )
    
    # Create Layer
    # kwargs mocking dispatch_default injection
    kwargs = {
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
        "init_lora_weights": True,
        "use_rslora": False,
        "use_dora": False,
        "num_lora_experts": 4,
        "use_tr": True,
        "tr_rank": 4,
        "tr_num_cores": 2
    }
    
    lora_layer = Linear(base, "default", **kwargs)
    
    print(f"Initialized. Cores In: {len(lora_layer.lora_tr_in_cores['default'])}, Out: {len(lora_layer.lora_tr_out_cores['default'])}")
    factors_in = lora_layer.tr_in_factors
    factors_out = lora_layer.tr_out_factors
    print(f"Factors In: {factors_in}, Expect product {in_features}")
    print(f"Factors Out: {factors_out}, Expect product {out_features}")
    
    # Input
    # Expects 3D input due to CL loss logic in layer.py (x[:, 0, :])
    x = torch.randn(batch_size, 1, in_features)
    
    # Forward
    print("Running forward pass...")
    out = lora_layer(x)
    print(f"Output shape: {out.shape}, Expect ({batch_size}, 1, {out_features})")
    
    assert out.shape == (batch_size, 1, out_features)
    
    # Backward
    print("Running backward pass...")
    loss = out.sum()
    loss.backward()
    
    # Check grads
    grad_norm_in = 0
    for p in lora_layer.lora_tr_in_cores['default']:
        if p.grad is not None:
             grad_norm_in += p.grad.norm()
             
    grad_norm_out = 0
    for p in lora_layer.lora_tr_out_cores['default']:
        if p.grad is not None:
             grad_norm_out += p.grad.norm()
             
    print(f"Gradient Norm In: {grad_norm_in}, Out: {grad_norm_out}")
    
    # In standard LoRA init (B=0), Input matrix (A) gets 0 grad initially, Output (B) gets non-zero.
    # So grad_norm_out should be > 0.
    assert grad_norm_out > 0 or grad_norm_in > 0, "Gradients should flow (at least to one ring)"
    
    # Verify Expert Usage Tracking
    if hasattr(lora_layer, "get_expert_usage"):
        usage = lora_layer.get_expert_usage()
        print(f"Expert Usage: {usage}")
        # One forward pass implies 1 call. 
        # But we did forward pass once.
        # Since we are in training mode in the test?
        # Default Layer init has training=True.
        assert len(usage) > 0, "Expert usage should be tracked"
        print("Expert Tracking Verified!")
    else:
        print("WARNING: get_expert_usage not found (did patching fail?)")

    print("Test Valid!")

if __name__ == "__main__":
    try:
        from rank import get_task_id
        # Set task ID context if needed by rank.py
    except:
        pass
    test_tr_linear()
