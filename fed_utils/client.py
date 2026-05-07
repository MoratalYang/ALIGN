import transformers
import os
from datasets import load_dataset
import copy
from collections import OrderedDict
import torch
from typing import Dict, Optional
from peft import (
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)

class GeneralClient:
    def __init__(
        self,
        client_id,
        model,
        data_path,
        output_dir,
    ):
        self.client_id = client_id
        self.model = model
        self.local_data_path = os.path.join(data_path, "local_training_{}.json".format(self.client_id))
        self.local_data = load_dataset("json", data_files=self.local_data_path)
        self.output_dir = output_dir
        self.local_output_dir = os.path.join(self.output_dir, "trainer_saved", "local_output_{}".format(self.client_id))


    def preprare_local_dataset(self, generate_and_tokenize_prompt, local_val_set_size):
        if local_val_set_size > 0:
            local_train_val = self.local_data["train"].train_test_split(
                test_size=local_val_set_size, shuffle=True, seed=42
            )
            self.local_train_dataset = (
                local_train_val["train"].shuffle().map(generate_and_tokenize_prompt)
            )
            self.local_eval_dataset = (
                local_train_val["test"].shuffle().map(generate_and_tokenize_prompt)
            )
        else:
            self.local_train_dataset = self.local_data["train"].shuffle().map(generate_and_tokenize_prompt)
            self.local_eval_dataset = None
        self.local_val_set_size = local_val_set_size

   
    def build_local_trainer(self,
                            tokenizer,
                            local_micro_batch_size,
                            gradient_accumulation_steps,
                            local_num_epochs,
                            local_learning_rate,
                            group_by_length,
                            ddp):
        self.train_args = transformers.TrainingArguments(
            per_device_train_batch_size=local_micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=0,
            num_train_epochs=local_num_epochs,
            learning_rate=local_learning_rate,
            fp16=True,
            logging_steps=1,
            optim="adamw_torch",
            eval_strategy="steps" if self.local_val_set_size > 0 else "no",
            save_strategy="steps",
            eval_steps=200 if self.local_val_set_size > 0 else None,
            save_steps=200,
            output_dir=self.local_output_dir,
            save_total_limit=1,
            load_best_model_at_end=True if self.local_val_set_size > 0 else False,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            dataloader_drop_last=False
        )
        self.local_trainer = transformers.Trainer(model=self.model,
                                                  train_dataset=self.local_train_dataset,
                                                  eval_dataset=self.local_eval_dataset,
                                                  args=self.train_args,
                                                  data_collator=transformers.DataCollatorForSeq2Seq(
                                                      tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
                                                  )
                                                  )

    def initiate_local_training(self, current_epoch=0):
        self.model.config.use_cache = False
        self.params_dict_old = copy.deepcopy(
            OrderedDict((name, param.detach()) for name, param in self.model.named_parameters() if "default" in name)
        )

        self.params_dict_new = OrderedDict(
            (name, param.detach()) for name, param in self.model.named_parameters() if "default" in name
        )

        new_adapter_weight = get_peft_model_state_dict(self.model, self.params_dict_new, "default")
        set_peft_model_state_dict(self.model, new_adapter_weight, "default")

    def train(self):
        self.local_trainer.train()

    def terminate_local_training(self, epoch, local_dataset_len_dict, previously_selected_clients_set, config):

        local_dataset_len_dict[self.client_id] = len(self.local_train_dataset)

        single_output_dir = os.path.join(self.output_dir, str(epoch), "local_output_{}".format(self.client_id))
        adapter_name = 'default'
        os.makedirs(single_output_dir, exist_ok=True)
        new_adapter_weight = get_peft_model_state_dict(
                self.model, adapter_name=adapter_name
            )
        torch.save(new_adapter_weight, single_output_dir + "/pytorch_model.bin")
        config.save_pretrained(single_output_dir)
        
        older_adapter_weight = get_peft_model_state_dict(self.model, self.params_dict_old, "default")
        set_peft_model_state_dict(self.model, older_adapter_weight, "default")
        previously_selected_clients_set = previously_selected_clients_set | set({self.client_id})
        last_client_id = self.client_id
        

        return self.model, local_dataset_len_dict, previously_selected_clients_set, last_client_id


class ALIGNTrainer(transformers.Trainer):

    def __init__(
        self,
        *args,
        direction_subspaces: Optional[Dict[str, torch.Tensor]] = None,
        base_lambda: float = 0.01,
        eps: float = 1e-12,
        debug: bool = True,
        **kwargs,
    ):
        self.direction_subspaces = direction_subspaces or {}
        self.base_lambda = base_lambda
        self.eps = eps
        self.current_epoch = 0
        self.debug = debug
        self._step_counter = 0
        super().__init__(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        base_loss, outputs = super().compute_loss(
            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
        )

        if len(self.direction_subspaces) == 0:
            return (base_loss, outputs) if return_outputs else base_loss

        dir_reg_loss = self._compute_direction_regularization(model)
        
        total_loss = base_loss + dir_reg_loss

        if self.debug and self._step_counter % 10 == 0:
            print(f"[Step {self._step_counter}] base_loss={base_loss.item():.6f}, "
                  f"dir_reg={dir_reg_loss.item():.6f},"
                  f"total_loss={total_loss.item():.6f}")
        
        self._step_counter += 1

        return (total_loss, outputs) if return_outputs else total_loss

    def _compute_direction_regularization(self, model) -> torch.Tensor:
        param_map = dict(model.named_parameters())
        device = next(model.parameters()).device
        
        total_loss = torch.zeros((), device=device)
        layer_count = 0

        for a_key, U_basis in self.direction_subspaces.items():
            if ".default." not in a_key:
                a_key_param = a_key.replace("lora_A.weight", "lora_A.default.weight")
                b_key_param = a_key.replace("lora_A.weight", "lora_B.default.weight")
            else:
                a_key_param = a_key
                b_key_param = a_key.replace("lora_A", "lora_B")
            
            if a_key_param not in param_map or b_key_param not in param_map:
                continue

            A = param_map[a_key_param]  # (r, k)
            B = param_map[b_key_param]  # (d, r)

            if A.dim() != 2 or B.dim() != 2:
                continue

            U = U_basis.to(device=B.device, dtype=B.dtype)
            
            UT_B = torch.matmul(U.T, B)
            U_UTB = torch.matmul(U, UT_B)
            B_perp = B - U_UTB
            
            residual = torch.matmul(B_perp, A)
            layer_loss = torch.norm(residual, p='fro') ** 2

            layer_loss = layer_loss.to(device=device)
            total_loss = total_loss + self.base_lambda * layer_loss
            layer_count += 1

        return total_loss

    def _verify_subspace_orthogonality(self) -> None:
        if not self.debug:
            return
        
        print("\n=== Subspace Orthogonality Verification ===")
        for a_key, U_basis in self.direction_subspaces.items():
            gram_matrix = torch.matmul(U_basis.T, U_basis)
            identity = torch.eye(gram_matrix.size(0), device=gram_matrix.device, dtype=gram_matrix.dtype)
            orthogonality_error = torch.norm(gram_matrix - identity, p='fro').item()
            print(f"Layer {a_key}: U shape={U_basis.shape}, orthogonality_error={orthogonality_error:.8f} "
                  f"(should be ~0 for orthonormal)")
        print("==========================================\n")


class ALIGNClient(GeneralClient):

    def __init__(
        self,
        client_id,
        model,
        data_path,
        output_dir,
        direction_subspaces: Dict[str, torch.Tensor],
        base_lambda: float = 0.01,
        eps: float = 1e-12,
        debug: bool = True,
    ):
        if not direction_subspaces:
            raise ValueError("direction_subspaces is required for ALIGNClient")
        
        super().__init__(client_id, model, data_path, output_dir)
        self.direction_subspaces = direction_subspaces
        self.base_lambda = base_lambda
        self.eps = eps
        self.debug = debug

    def build_local_trainer(
        self,
        tokenizer,
        local_micro_batch_size,
        gradient_accumulation_steps,
        local_num_epochs,
        local_learning_rate,
        group_by_length,
        ddp,
    ):
        self.train_args = transformers.TrainingArguments(
            per_device_train_batch_size=local_micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=0,
            num_train_epochs=local_num_epochs,
            learning_rate=local_learning_rate,
            fp16=True,
            logging_steps=1,
            optim="adamw_torch",
            eval_strategy="steps" if self.local_val_set_size > 0 else "no",
            save_strategy="steps",
            eval_steps=200 if self.local_val_set_size > 0 else None,
            save_steps=200,
            output_dir=self.local_output_dir,
            save_total_limit=1,
            load_best_model_at_end=True if self.local_val_set_size > 0 else False,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            dataloader_drop_last=False,
        )

        collator = transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        )

        self.local_trainer = ALIGNTrainer(
            model=self.model,
            train_dataset=self.local_train_dataset,
            eval_dataset=self.local_eval_dataset,
            args=self.train_args,
            data_collator=collator,
            direction_subspaces=self.direction_subspaces,
            base_lambda=self.base_lambda,
            eps=self.eps,
            debug=self.debug,
        )

