from data.multi_task_sample import AutoTask, TaskCollator, MultiTaskDataLoader
from transformers import T5Config, T5Tokenizer, T5ForConditionalGeneration, TrainingArguments, HfArgumentParser, Trainer
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from typing import Optional, List, Union
from dataclasses import dataclass, field
from trainer import MyTrainer
import torch
import random
import numpy as np
import os
import datasets
from rank import *
from metrics import accuracy, pearson_corrcoef, matthews_corrcoef
from sklearn.metrics import f1_score
from models.t5_time_series import T5ForTimeSeries
import datetime
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    plt.switch_backend('Agg')
    from sklearn.metrics import confusion_matrix
except ImportError:
    print("Visualization libraries (matplotlib, seaborn, sklearn) not found. Visualization will be skipped.")
    plt = None

@dataclass
class MyArguments:
    model_name_or_path: Optional[str] = field(default=None)
    tasks: Optional[List[str]] = field(default_factory=lambda: ['cola', 'mnli', 'mrpc', 'qnli', 'qqp', 'rte', 'sst2'])
    max_length: Optional[int] = field(default=128)
    use_lora: bool = field(default=True)
    lora_rank: Optional[int] = field(default=16)
    lora_alpha: Optional[int] = field(default=32)
    target_modules: Optional[List[str]] = field(default_factory=lambda: ["q", "v"])
    epochs: Optional[int] = field(default=10)
    smooth_distribution: bool = field(default=True)
    sample_by_loss: bool = field(default=False)
    use_dyrank: bool = field(default=False)
    use_share_module: bool = field(default=False)
    ts_input_dim: int = field(default=1024)
    num_lora_experts: int = field(default=8, metadata={"help": "Number of LoRA experts"})
    use_tr: bool = field(default=False, metadata={"help": "Whether to use Tensor Ring LoRA"})
    tr_rank: int = field(default=8, metadata={"help": "Tensor Ring bond dimension rank"})
    tr_num_cores: int = field(default=3, metadata={"help": "Number of Tensor Ring cores"})
    use_rank: bool = field(default=True, metadata={"help": "If True, use dynamic rank (nested slicing). If False, use multi-expert (disjoint parameters)."})

parser = HfArgumentParser((TrainingArguments, MyArguments))
training_args, data_args = parser.parse_args_into_dataclasses()
training_args.remove_unused_columns = False

torch.manual_seed(training_args.seed)
torch.cuda.manual_seed_all(training_args.seed)
np.random.seed(training_args.seed)
random.seed(training_args.seed)

#tasks = ['stsb']
tasks = data_args.tasks
print(tasks)
#['cola', 'mnli', 'mrpc', 'qnli', 'qqp', 'rte', 'sst2']
dataset_class = AutoTask
train_datasets = [dataset_class.get(task).get_dataset(
    split="train") for task in tasks]#1238 1079
eval_datasets = ({task: dataset_class.get(task, seed=1189).get_dataset(
                split="validation") for task in tasks})

# --- Auto-detect Dimensions ---
if train_datasets:
    try:
        # Check first sample of first dataset
        sample = train_datasets[0][0] 
        # Check for 'time_series_input' (used in TaskCollator)
        if 'time_series_input' in sample:
            input_data = sample['time_series_input']
            # Assume shape is (seq_len, feature_dim)
            if hasattr(input_data, 'shape'):
                detected_dim = input_data.shape[-1]
            elif isinstance(input_data, list):
                # If list of lists
                detected_dim = len(input_data[0]) 
            else:
                detected_dim = data_args.ts_input_dim

            print(f">>> Auto-Config: Verified input dimension from data: {detected_dim}")
            if detected_dim != data_args.ts_input_dim:
                print(f">>> WARNING: Overriding provided --ts_input_dim {data_args.ts_input_dim} with detected {detected_dim}")
                data_args.ts_input_dim = detected_dim
    except Exception as e:
        print(f">>> Auto-Config Warning: Could not infer input dimension: {e}")
# ------------------------------

dataset_sizes = [len(train_dataset) for train_dataset in train_datasets]
print(train_datasets)
print({tasks[i]:dataset_sizes[i] for i in range(len(tasks))})
# train_datasets = datasets.concatenate_datasets(train_datasets)
# print(train_datasets)

# 加载 RoBERTa tokenizer
config = T5Config.from_pretrained(data_args.model_name_or_path)
tokenizer = T5Tokenizer.from_pretrained(data_args.model_name_or_path)

# Use T5ForTimeSeries
model = T5ForTimeSeries.from_pretrained(data_args.model_name_or_path, ts_input_dim=data_args.ts_input_dim)

# --- Explicitly Initialize Projection Layer to avoid uninitialized memory garbage ---
torch.nn.init.xavier_uniform_(model.ts_projection.weight)
if model.ts_projection.bias is not None:
    torch.nn.init.zeros_(model.ts_projection.bias)
# ----------------------------------------------------------------------------------

if data_args.use_lora:
    lora_config = LoraConfig(
        r=data_args.lora_rank,
        lora_alpha=data_args.lora_alpha,
        target_modules=data_args.target_modules,
        num_lora_experts=data_args.num_lora_experts,
        num_tasks=len(data_args.tasks),
        use_tr=data_args.use_tr,
        tr_rank=data_args.tr_rank,
        tr_num_cores=data_args.tr_num_cores,
        use_rank=data_args.use_rank,
        # 即论文图中右边两个模块输出的dropout
        lora_dropout=0.1,
        bias="none",
        # 说明任务类型，从而影响模型的架构，loss，输出形式
        #task_type='CAUSAL_LM'
        task_type="SEQ_2_SEQ_LM",
        modules_to_save=["ts_projection"]
    )
    model = get_peft_model(model, lora_config)
    print(data_args.target_modules)
    model.print_trainable_parameters() 
    #print(model)
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(name)
# for name, param in model.named_parameters():
#     if param.requires_grad:
#         print(name)

def lmap(f, x) -> List:
    """list(map(f, x))"""
    return list(map(f, x))

def compute_metrics(eval_prediction):
    predictions = eval_prediction.predictions
    labels = eval_prediction.label_ids
    
    # Decode predictions and labels
    if isinstance(predictions, tuple):
        predictions = predictions[0]
        
    # Replace -100 in labels with pad_token_id
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    
    pred_str = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Clean strings
    pred_str = lmap(str.strip, pred_str)
    label_str = lmap(str.strip, label_str)
    
    print(f"*** Evaluation Results (Task ID: {get_task_id()}) ***")
    print(f"Predictions (first 20): {pred_str[:20]}")
    print(f"Labels (first 20):      {label_str[:20]}")
    
    metrics = {}
    current_task_id = get_task_id()
    
    if current_task_id == 0: # CWRU (Classification)
        metrics.update(accuracy(pred_str, label_str))
        metrics.update(matthews_corrcoef(pred_str, label_str))
        metrics.update({"f1": f1_score(label_str, pred_str, average='macro')})
        
    elif current_task_id == 1: # XJTU-SY (Regression)
        try:
            pred_vals = []
            label_vals = []
            for p, l in zip(pred_str, label_str):
                try:
                    p_val = float(p)
                except ValueError:
                    p_val = 0.0 
                try:
                    l_val = float(l)
                except ValueError:
                    l_val = 0.0
                pred_vals.append(p_val)
                label_vals.append(l_val)
            
            pred_vals = np.array(pred_vals)
            label_vals = np.array(label_vals)
            
            mse = np.mean((pred_vals - label_vals) ** 2)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(pred_vals - label_vals))
            
            metrics = {
                "rmse": rmse,
                "mae": mae
            }
        except Exception as e:
            print(f"Error computing regression metrics: {e}")
            metrics = {"rmse": 0.0, "mae": 0.0}

    elif current_task_id == 2: # PSM (Anomaly Detection)
        metrics.update(accuracy(pred_str, label_str))
        try:
            # Sanitize: If pred is not '1', treat as '0' for binary f1 calc logic
            # This handles '2', '3', 'garbage' without crashing sklearn
            clean_preds = ['1' if p == '1' else '0' for p in pred_str]
            metrics.update({"f1": f1_score(label_str, clean_preds, average='binary', pos_label='1')})
        except Exception as e:
             print(f"Error computing PSM F1: {e}")
             metrics.update({"f1": 0.0})

    # Visualization
    if plt:
        try:
            vis_dir = os.path.join(training_args.output_dir, "visualizations")
            os.makedirs(vis_dir, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            
            if current_task_id == 0: # CWRU Confusion Matrix
                # Filter out invalid labels for confusion matrix
                valid_indices = [i for i, l in enumerate(label_str) if l.isdigit()]
                if valid_indices:
                    y_true = [int(label_str[i]) for i in valid_indices]
                    y_pred = []
                    for i in valid_indices:
                        try:
                            y_pred.append(int(pred_str[i]))
                        except:
                            y_pred.append(-1) # Invalid prediction
                            
                    # Only plot if we have data
                    if y_true and y_pred:
                        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
                        plt.figure(figsize=(10, 8))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
                        plt.title(f'Confusion Matrix (Task {current_task_id})')
                        plt.xlabel('Predicted')
                        plt.ylabel('True')
                        plt.savefig(os.path.join(vis_dir, f"task_{current_task_id}_cm_{timestamp}.png"))
                        plt.close()
                        
            elif current_task_id == 1: # XJTU-SY Scatter Plot
                if 'pred_vals' in locals() and 'label_vals' in locals():
                    plt.figure(figsize=(10, 8))
                    plt.scatter(label_vals, pred_vals, alpha=0.5)
                    
                    # Diagonal line
                    min_val = min(np.min(label_vals), np.min(pred_vals))
                    max_val = max(np.max(label_vals), np.max(pred_vals))
                    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
                    
                    plt.title(f'Prediction vs Truth (Task {current_task_id})')
                    plt.xlabel('True RUL')
                    plt.ylabel('Predicted RUL')
                    plt.savefig(os.path.join(vis_dir, f"task_{current_task_id}_scatter_{timestamp}.png"))
                    plt.close()

            elif current_task_id == 2: # PSM Confusion Matrix
                try:
                    # Filter out invalid labels if any, though for PSM we expect 0/1
                    valid_indices = [i for i, l in enumerate(label_str) if l in ["0", "1"]]
                    if valid_indices:
                        y_true = [label_str[i] for i in valid_indices]
                        y_pred = [pred_str[i] if pred_str[i] in ["0", "1"] else "0" for i in valid_indices] # Default to 0 if invalid

                        cm = confusion_matrix(y_true, y_pred, labels=["0", "1"])
                        plt.figure(figsize=(8, 6))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Normal", "Anomaly"], yticklabels=["Normal", "Anomaly"])
                        plt.xlabel('Predicted')
                        plt.ylabel('True')
                        plt.title('Confusion Matrix - PSM')
                        plt.savefig(os.path.join(vis_dir, f"psm_cm_{timestamp}.png"))
                        plt.close()
                except Exception as e:
                    print(f"Error plotting PSM confusion matrix: {e}")
        except Exception as e:
            print(f"Error generating visualization: {e}")
            
    print(f"\n*** Current Task-to-Expert Mapping (Epoch/Step) ***")
    num_tasks = len(tasks) 
    
    for name, module in model.named_modules():
        # --- 修改点：去掉 "lora" in name 的判断 ---
        # 只要该模块拥有 get_expert_map 方法，就说明它是我们自定义的 Linear 层
        if hasattr(module, "get_expert_map"): 
            try:
                mapping = module.get_expert_map(num_tasks=num_tasks)
                # 打印层名和映射结果
                print(f"Layer {name}: {mapping}")
            except Exception as e:
                print(f"Could not get expert map for {name}: {e}")
    print("***************************************************\n")
    
    return metrics

my_trainer = MyTrainer(model=model, 
                       config=config,
                        args=training_args,
                        train_dataset=train_datasets,
                        eval_dataset=eval_datasets,
                        data_collator=TaskCollator(tokenizer, data_args=data_args),
                        #data_collator=data_collator,
                        compute_metrics=compute_metrics,
                        tokenizer=tokenizer,
                        )


my_trainer.train()
