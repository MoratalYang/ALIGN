import os
import json
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict


def _load_local_state(output_dir, client_id, current_epoch, device="cpu"):
    for epoch_idx in range(current_epoch, -1, -1):
        candidate = os.path.join(output_dir, str(epoch_idx), f"local_output_{client_id}", "pytorch_model.bin")
        if os.path.exists(candidate):
            return torch.load(candidate, map_location=device)
    return None


def _eval_dataset(model, dataset, batch_size, device):
    data_loader = DataLoader(dataset, batch_size=batch_size)
    loss_list = []
    for inputs in tqdm(data_loader):
        with torch.no_grad():
            batch = {k: v.to(device) for k, v in inputs.items() if k in ['input_ids', 'attention_mask', 'labels']}
            output = model(**batch)
            loss_list.append(output[0].cpu())
    return sum(loss_list) / len(loss_list)


def global_evaluation(model, data_files, generate_and_tokenize_prompt, batch_size, device):
    data = load_dataset("json", data_files=data_files)
    val_data = data["train"].shuffle().map(generate_and_tokenize_prompt)
    val_data = val_data.with_format('torch')
    return _eval_dataset(model, val_data, batch_size, device)