from collections import OrderedDict
import abc
import datasets
import functools
import logging
import numpy as np
import torch
from typing import Callable, Dict, Mapping, List
from datasets import load_from_disk
from torch.utils.data import DataLoader
from torch.utils.data.dataset import IterableDataset
import torch.distributed as dist
import sys
import random
from rank import *
import os
logger = logging.getLogger(__name__)
root_path = 'F:/workspace/py/llm/MoRE-main/data/glue'
class AbstractTaskDataset(abc.ABC):
    root_path=root_path
    name = NotImplemented
    split_to_data_split: Mapping[str, str] = \
        {"train": "train", "validation": "validation", "test": "test"}

    def __init__(self, seed=2023):
        # Call the parent constructor if there was one, though abc.ABC doesn't have one.
        # This line is kept as per instruction, assuming it's for future-proofing or a conceptual base class.
        # super().__init__(seed=seed) # abc.ABC has no __init__
        self.seed = seed
        self.seed = seed
            
    def load_dataset(self, split: int):
        dataset = load_from_disk(f'{self.root_path}/{self.name}_with_prompt')[split]
        return dataset

    def get_dataset(self, split):
        split = self.split_to_data_split[split]
        dataset = self.load_dataset(split=split)
        if self.name in ['mrpc', 'rte', 'cola', 'stsb'] and split != 'train':
            generator = torch.Generator()
            generator.manual_seed(self.seed)
            validation_size = len(dataset)
            indices = torch.randperm(validation_size, generator=generator).tolist()
            return dataset.select(indices[validation_size // 2:])
        return dataset



class MRPCTaskDataset(AbstractTaskDataset):
    dataset_path = root_path + 'mrpc_with_prompt'
    name = "mrpc"
    label_list = ["0", "1"]
    target_map = {'0':'yes', '1':'no'}
    split_to_data_split = {"train": "train",
                           "validation": "validation",
                           "test": "validation"}



class COLATaskDataset(AbstractTaskDataset):
    dataset_path = root_path + 'cola_with_prompt'
    name = "cola"
    label_list = ["0", "1"]
    target_map = {'0':'no', '1':'yes'}
    split_to_data_split = {"train": "train",
                           "validation": "validation",
                           "test": "validation"}



class SST2TaskDataset(AbstractTaskDataset):
    dataset_path = root_path + 'sst2_with_prompt'
    name = "sst2"
    label_list = ["0", "1"]
    target_map = {'0':'negative', '1':'positive'}
    split_to_data_split = {"train": "train",
                           "validation": "validation",
                           "test": "validation"}


class STSBTaskDataset(AbstractTaskDataset):
    dataset_path = root_path + 'stsb_with_prompt'
    name = "stsb"
    label_list = ['0', '1', '2', '3', '4', '5']
    target_map = {'0':'0', '1':'1', '2':'2', '3':'3', '4':'4', '5':'5'}
    split_to_data_split = {"train": "train",
                           "validation": "validation",
                           "test": "validation"}


class QQPTaskDataset(AbstractTaskDataset):
    dataset_path = root_path + 'qqp_with_prompt'
    name = "qqp"
    label_list = ["0", "1"]
    target_map = {'0':'no', '1':'yes'}
    split_to_data_split = {"train": "train",
                           "validation": "validation",
                           "test": "validation"}


class MNLITaskDataset(AbstractTaskDataset):
    dataset_path = root_path + 'mnli_with_prompt'
    name = "mnli"
    label_list = ["0", "1", "2"]
    target_map = {'0':'positive', '1':'neutral', '2':'negative'}
    split_to_data_split = {"train": "train",
                           "validation": "validation_matched",
                           "test": "validation_mismatched"}

class QNLITaskDataset(AbstractTaskDataset):
    dataset_path = root_path + 'qnli_with_prompt'
    name = "qnli"
    label_list = ["0", "1"]
    target_map = {'0':'yes', '1':'no'}
    split_to_data_split = {"train": "train",
                           "validation": "validation",
                           "test": "validation"}


class RTETaskDataset(AbstractTaskDataset):
    dataset_path = root_path + 'rte_with_prompt'
    name = "rte"
    label_list = ["0", "1"]
    target_map = {'0':'yes', '1':'no'}
    split_to_data_split = {"train": "train",
                           "validation": "validation",
                           "test": "validation"}



    def __len__(self):
        # 返回数据集的长度
        return self.total_steps

class CWRUTaskDataset(AbstractTaskDataset):
    root_path = 'F:/workspace/py/llm/MoRE-main/data/cwru'
    name = "cwru"
    label_list = [str(i) for i in range(4)] 
    target_map = {str(i): str(i) for i in range(4)}
    split_to_data_split = {"train": "train",
                           "validation": "test",
                           "test": "test"}

    def load_dataset(self, split: int):
        # split is 'train' or 'test' based on split_to_data_split
        if split == 'train':
            X = np.load(os.path.join(self.root_path, 'x_train.npy'))
            y = np.load(os.path.join(self.root_path, 'y_train.npy'))
        else:
            X = np.load(os.path.join(self.root_path, 'x_test.npy'))
            y = np.load(os.path.join(self.root_path, 'y_test.npy'))
        
        # Create a list of dicts
        data = []
        for i in range(len(X)):
            data.append({
                'time_series_input': X[i],
                'label': str(y[i]),
                'prompt': "Diagnose the fault based on the vibration signal: "
            })
            
        # Convert to Hugging Face Dataset
        dataset = datasets.Dataset.from_list(data)
        return dataset

class XJTUSYTaskDataset(AbstractTaskDataset):
    root_path = 'F:/workspace/py/llm/MoRE-main/data/xjtu-sy'
    name = "xjtu-sy"
    # Regression task, labels are continuous values 0-1
    # We don't strictly need a label_list for regression in the same way, 
    # but the tokenizer needs to know what tokens to expect if we were doing classification.
    # For T5 regression, we generate text representing the number.
    label_list = None 
    target_map = None
    split_to_data_split = {"train": "train",
                           "validation": "test",
                           "test": "test"}

    def load_dataset(self, split: int):
        if split == 'train':
            X = np.load(os.path.join(self.root_path, 'x_train.npy'))
            y = np.load(os.path.join(self.root_path, 'y_train.npy'))
        else:
            X = np.load(os.path.join(self.root_path, 'x_test.npy'))
            y = np.load(os.path.join(self.root_path, 'y_test.npy'))
        
        data = []
        for i in range(len(X)):
            # Format label as string with limited precision to be tokenizable
            label_str = "{:.4f}".format(y[i])
            data.append({
                'time_series_input': X[i],
                'label': label_str,
                'prompt': "Predict the remaining useful life based on the vibration signal: "
            })
            
        dataset = datasets.Dataset.from_list(data)
        return dataset

class PSMTaskDataset(AbstractTaskDataset):
    root_path = 'F:/workspace/py/llm/MoRE-main/data/psm'
    name = "psm"
    label_list = ["0", "1"]
    target_map = {'0': '0', '1': '1'}
    split_to_data_split = {"train": "train",
                           "validation": "test",
                           "test": "test"}

    def load_dataset(self, split: int):
        if split == 'train':
            X = np.load(os.path.join(self.root_path, 'x_train.npy'))
            y = np.load(os.path.join(self.root_path, 'y_train.npy'))
        else:
            X = np.load(os.path.join(self.root_path, 'x_test.npy'))
            y = np.load(os.path.join(self.root_path, 'y_test.npy'))
        
        data = []
        for i in range(len(X)):
            data.append({
                'time_series_input': X[i],
                'label': str(int(y[i])),
                'prompt': "Detect anomaly in the server metrics: "
            })
            
        dataset = datasets.Dataset.from_list(data)
        return dataset

TASK_MAPPING = OrderedDict([
    ('cola', COLATaskDataset),
    ('sst2', SST2TaskDataset),
    ('stsb', STSBTaskDataset),
    ('qqp', QQPTaskDataset),
    ('mnli', MNLITaskDataset),
    ('qnli', QNLITaskDataset),
    ('rte', RTETaskDataset),
    ('mrpc', MRPCTaskDataset),
    ('cwru', CWRUTaskDataset),
    ('xjtu-sy', XJTUSYTaskDataset),
    ('psm', PSMTaskDataset)]
)


class AutoTask:
    @classmethod
    def get(self, task_name, seed=42):
        if task_name in TASK_MAPPING:
            return TASK_MAPPING[task_name](seed=seed)
        raise ValueError(
            "Unrecognized task {} for AutoTask Model: {}.\n"
            "Task name should be one of {}.".format(
                ", ".join(c for c in TASK_MAPPING.keys())
            )
        )
        
class TaskCollator:
    def __init__(self, tokenizer, data_args):
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id
        self.max_target_len = self.calc_target_max_len()
        assert (
            self.pad_token_id is not None
        ), f"pad_token_id is not defined for ({self.tokenizer.__class__.__name__}), it must be defined."
        self.data_args = data_args
        self.ts_input_dim = getattr(data_args, 'ts_input_dim', 1024)

    def __call__(self, batch) -> Dict[str, torch.Tensor]:
        input_batch = self.input_encode(batch)
        target_batch = self.target_encode(batch)
        decoder_input_ids = target_batch['input_ids'].clone()
        decoder_input_ids[:, 1:] = target_batch['input_ids'][:, :-1]
        decoder_input_ids[:, 0] = self.pad_token_id
        labels = target_batch['input_ids'].clone()
        labels[target_batch['input_ids'] == self.pad_token_id] = -100
        
        result = {
            "input_ids":input_batch['input_ids'],
            "attention_mask":input_batch['attention_mask'],
            "decoder_input_ids":decoder_input_ids,
            "labels":labels
        }
        
        # Handle time-series input
        if 'time_series_input' in batch[0]:
            ts_inputs = [torch.tensor(x['time_series_input'], dtype=torch.float32) for x in batch]
            # Stack them: (batch_size, seq_len, input_dim)
            # Assuming all have same shape for now, or we might need padding
            # X_train.npy shape is likely (num_samples, seq_len, input_dim) or (num_samples, input_dim)
            # If it's (num_samples, input_dim), we might need to reshape to (num_samples, 1, input_dim) or similar
            # For now, let's assume they are already in the right shape or just stack them.
            # If they are 1D arrays (features), we might treat them as sequence length 1 or reshape.
            # Let's check the shape in verification. For now, simple stack.
            ts_inputs = torch.stack(ts_inputs)
            if ts_inputs.dim() == 2:
                # (batch_size, input_dim) -> (batch_size, 1, input_dim)
                ts_inputs = ts_inputs.unsqueeze(1)
            result['time_series_inputs'] = ts_inputs
            
        return result

    def input_encode(self, batch) -> Dict[str, torch.Tensor]:
        batch_encoding = self.tokenizer(
            [x["prompt"] for x in batch],
            padding='max_length',   
            return_tensors='pt',
            truncation=True, 
            max_length=self.data_args.max_length
        )
        return batch_encoding
    
    def target_encode(self, batch) -> Dict[str, torch.Tensor]:
        batch_encoding = self.tokenizer(
            [x["label"] for x in batch],
            padding='max_length',   
            return_tensors='pt',
            truncation=True, 
            max_length=self.max_target_len
        )
        return batch_encoding
    
    def calc_target_max_len(self):
        word_list = [str(np.round(label, decimals=1)) for label in np.arange(0, 5.2, 0.2)]
        word_list += ['unacceptable', 'acceptable', 'entailment', 'neutral', 'contradiction', 
                      'not_equivalent', 'equivalent', 'not_entailment', 'not_duplicate', 'duplicate', 'negative', 'positive']
        # Add CWRU labels
        word_list += [str(i) for i in range(10)]
        # Add XJTU-SY labels (range 0-100, formatted as float)
        word_list += ["{:.4f}".format(i) for i in [0, 100]]
        max_len = 0
        for word in word_list:
            ids = self.tokenizer.encode(word)
            max_len = max(max_len, len(ids))
            #print(word, ids, len(ids), self.tokenizer.decode(ids))
        return max_len
    
class MultiTaskDataLoader(DataLoader):
    def __init__(self, datasets, data_collator, batch_size, data_args=None, seed=2023, num_epochs=10, **kwargs):
        self.datasets = datasets
        self.seed = seed
        random.seed(self.seed)
        # for i, dataset in enumerate(self.datasets):
        #     self.datasets[i] = dataset.shuffle()
        self.data_args = data_args
        self.dataset_iters = [iter(loader) for loader in datasets]
        self.data_collator = data_collator
        self.data_sizes = [len(dataset) for dataset in self.datasets]
        self.dataset_probabilities = np.array(self.data_sizes) / sum(self.data_sizes)
        self.dataset_probabilities = np.exp(self.dataset_probabilities) / np.sum(np.exp(self.dataset_probabilities))
        #self.dataset_probabilities = np.array([1/7] * 7)
        #prob = [0.03, 0.75, 0.01, 0.25, 0.75, 0.01, 0.2]
        #prob = [0.1, 0.6, 0.05, 0.2, 0.6, 0.05, 0.15]
        #prob = [0.1, 0.5, 0.05, 0.2, 0.5, 0.05, 0.15]
        #prob = [0.15, 0.5, 0.1, 0.25, 0.5, 0.15, 0.2]
        #self.dataset_probabilities = np.array(prob) / sum(np.array(prob))
        print(self.dataset_probabilities)
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        num_gpus = 1 # dist.get_world_size()
        self.total_steps = int((sum(self.data_sizes) * self.num_epochs) // (self.batch_size * num_gpus))
        self.current_step = 0
        super(MultiTaskDataLoader, self).__init__(datasets, batch_size=batch_size, **kwargs)

    def __iter__(self):
        self.current_step = 0  # Reset counter for each epoch
        while self.current_step <= self.total_steps:
            random_dataset_idx = np.random.choice(
                len(self.datasets),
                p=self.dataset_probabilities
            )
            set_task_id(random_dataset_idx)
            try:
                samples = [next(self.dataset_iters[random_dataset_idx]) for _ in range(self.batch_size)]
                collated_sample = self.data_collator(samples)
                yield collated_sample
                
            except StopIteration:
                #self.datasets[random_dataset_idx] = self.datasets[random_dataset_idx].shuffle()
                self.dataset_iters[random_dataset_idx] = iter(self.datasets[random_dataset_idx])
                set_task_id(random_dataset_idx)
                samples = [next(self.dataset_iters[random_dataset_idx]) for _ in range(self.batch_size)]
                collated_sample = self.data_collator(samples)
                yield collated_sample

            self.current_step += 1
    
    def __len__(self):
        # 返回数据集的长度
        return self.total_steps