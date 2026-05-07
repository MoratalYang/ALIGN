import os
from typing import List
from tqdm import tqdm
import fire
import torch
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    get_peft_model_state_dict,
)
from fed_utils import (
    FedAvg,
    ALIGNServer,
    compute_layer_frechet_variance,
    client_selection,
    global_evaluation,
    GeneralClient,
    ALIGNClient,
    seed_torch,
)
import datasets
from utils.modeling import (
    configure_tokenizer_and_model,
    load_causal_lm,
    load_tokenizer,
    resolve_lora_target_modules,
)
from utils.prompter import Prompter
import wandb

datasets.utils.logging.set_verbosity_error()


def fl_finetune(
        global_model: str = '/',
        data_path: str = './data/dataset1',
        output_dir: str = 'lora-shepherd',
        client_selection_strategy: str = 'random',
        client_selection_frac: float = 0.1,
        num_communication_rounds: int = 50,
        num_clients: int = 8,
        subsets: int = 0,
        method: str = 'fedavg',
        proj_agg_eps: float = 1e-8,
        proj_tem: int = 1,
        dir_align: bool = False,
        dir_align_rank: int = 2,
        dir_align_base_lambda: float = 0.01,
        dir_align_warmup_rounds: int = 2,
        local_batch_size: int = 128,
        local_micro_batch_size: int = 8,
        local_num_epochs: int = 3,
        local_learning_rate: float = 3e-4,
        local_val_set_size: int = 0,
        val_data_path: str = "./data/dataset1/flan_test_200_selected_nstrict_1.jsonl",
        local_save_steps: int = 3,
        cutoff_len: int = 512,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: List[str] = [
            "auto",
        ],
        train_on_inputs: bool = False,
        group_by_length: bool = False,
    resume_from_checkpoint: str = None,
    prompt_template_name: str = "alpaca_short",
        wandb_project: str = "huggingface",
        wandb_run_name: str = "",
    wandb_watch: str = "",
    wandb_log_model: str = "",
        seed: int = 42,
):
    seed_torch(seed)

    method = method.lower()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_rank0 = local_rank == 0

    use_wandb = len(wandb_project) > 0 or (
        "WANDB_PROJECT" in os.environ and len(os.environ["WANDB_PROJECT"]) > 0
    )
    if len(wandb_project) > 0:
        os.environ["WANDB_PROJECT"] = wandb_project
    if len(wandb_watch) > 0:
        os.environ["WANDB_WATCH"] = wandb_watch
    if len(wandb_log_model) > 0:
        os.environ["WANDB_LOG_MODEL"] = wandb_log_model

    if use_wandb and is_rank0:
        wandb.init(
            project=os.environ.get("WANDB_PROJECT"),
            name=wandb_run_name if len(wandb_run_name) > 0 else output_dir,
        )

    if is_rank0:
        print(
            f"Federated Finetuning LLM-LoRA with params:\n"
            f"global_model: {global_model}\n"
            f"data_path: {data_path}\n"
            f"output_dir: {output_dir}\n"
            f"client_selection_strategy: {client_selection_strategy}\n"
            f"client_selection_frac: {client_selection_frac}\n"
            f"num_communication_rounds: {num_communication_rounds}\n"
            f"num_clients: {num_clients}\n"
            f"method: {method}\n"
            f"dir_align: {dir_align}\n"
            f"dir_align_rank: {dir_align_rank}\n"
            f"dir_align_base_lambda: {dir_align_base_lambda}\n"
            f"dir_align_warmup_rounds: {dir_align_warmup_rounds}\n"
            f"proj_agg_eps: {proj_agg_eps}\n"
            f"proj_tem: {proj_tem}\n"
            f"local_batch_size: {local_batch_size}\n"
            f"local_micro_batch_size: {local_micro_batch_size}\n"
            f"local_num_epochs: {local_num_epochs}\n"
            f"local_learning_rate: {local_learning_rate}\n"
            f"local_val_set_size: {local_val_set_size}\n"
            f"local_save_steps: {local_save_steps}\n"
            f"cutoff_len: {cutoff_len}\n"
            f"lora_r: {lora_r}\n"
            f"lora_alpha: {lora_alpha}\n"
            f"lora_dropout: {lora_dropout}\n"
            f"lora_target_modules: {lora_target_modules}\n"
            f"train_on_inputs: {train_on_inputs}\n"
            f"group_by_length: {group_by_length}\n"
            f"resume_from_checkpoint: {resume_from_checkpoint or False}\n"
            f"prompt template: {prompt_template_name}\n"
            f"seed: {seed}\n"
        )

    assert (
        global_model
    ), "Please specify a --global_model, e.g. --global_modell='decapoda-research/llama-7b-hf'"

    data_path = os.path.join(data_path, str(num_clients))
    assert os.path.exists(data_path), "Please generate the data files for each client"

    gradient_accumulation_steps = local_batch_size // local_micro_batch_size
    prompter = Prompter(prompt_template_name)
    device_map = "auto"
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    model = load_causal_lm(
        global_model,
        device_map=device_map,
        torch_dtype=torch.float16,
    )

    tokenizer = load_tokenizer(global_model, padding_side="left")
    configure_tokenizer_and_model(tokenizer, model)

    def tokenize(prompt, add_eos_token=True):
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding=False,
            return_tensors=None,
        )
        if (
                result["input_ids"][-1] != tokenizer.eos_token_id
                and len(result["input_ids"]) < cutoff_len
                and add_eos_token
        ):
            result["input_ids"].append(tokenizer.eos_token_id)
            result["attention_mask"].append(1)

        result["labels"] = result["input_ids"].copy()

        return result

    def generate_and_tokenize_prompt(data_point):
        full_prompt = prompter.generate_prompt(
            data_point["instruction"],
            data_point["input"] if 'input' in data_point.keys() else None,
            data_point["output"],
        )
        tokenized_full_prompt = tokenize(full_prompt)
        if not train_on_inputs:
            user_prompt = prompter.generate_prompt(
                data_point["instruction"], data_point["input"] if 'input' in data_point.keys() else None,
            )
            tokenized_user_prompt = tokenize(user_prompt, add_eos_token=False)
            user_prompt_len = len(tokenized_user_prompt["input_ids"])

            tokenized_full_prompt["labels"] = [-100] * user_prompt_len + tokenized_full_prompt["labels"][user_prompt_len:]
        return tokenized_full_prompt

    def normalize_conflict_scores(conflict_dict):
        if not conflict_dict:
            return {}
        values = list(conflict_dict.values())
        max_v = max(values)
        min_v = min(values)
        denom = max_v - min_v
        if denom <= 0:
            return {k: 0.0 for k in conflict_dict}
        return {k: float((v - min_v) / denom) for k, v in conflict_dict.items()}

    def load_client_weights_for_round(selected_clients, base_output_dir, round_idx):
        weights = []
        for client_id in selected_clients:
            client_path = os.path.join(
                base_output_dir, str(round_idx), f"local_output_{client_id}", "pytorch_model.bin"
            )
            if os.path.exists(client_path):
                weights.append(torch.load(client_path, map_location="cpu"))
        return weights

    model = prepare_model_for_kbit_training(model)
    resolved_lora_target_modules = resolve_lora_target_modules(model, lora_target_modules)
    config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=resolved_lora_target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, config)

    if is_rank0:
        print(f"resolved_lora_target_modules: {resolved_lora_target_modules}")

    
    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    print("The process of federated instruction-tuning has started..")
    previously_selected_clients_set = set()
    local_dataset_len_dict = dict()
    output_dir = os.path.join('./output', output_dir)
    prv = {}
    
    dir_align_subspaces = {}

    proj_subspace_cache = {}
    proj_conflict_cache = {}
    proj_fv_cache = {}

    for epoch in tqdm(range(num_communication_rounds)):
        
        print("\nConducting the client selection")
        selected_clients_set = client_selection(num_clients, client_selection_frac, client_selection_strategy,
                                                other_info=epoch, subsets=subsets)

        for client_id in selected_clients_set:

            if dir_align and dir_align_subspaces and epoch >= dir_align_warmup_rounds:
                client = ALIGNClient(
                    client_id,
                    model,
                    data_path,
                    output_dir,
                    direction_subspaces=dir_align_subspaces,
                    base_lambda=dir_align_base_lambda,
                )
            else:
                client = GeneralClient(
                    client_id,
                    model,
                    data_path,
                    output_dir,
                )

            print("\nPreparing the local dataset and trainer for Client_{}".format(client_id))
            client.preprare_local_dataset(generate_and_tokenize_prompt, local_val_set_size)

            client.build_local_trainer(tokenizer,
                                       local_micro_batch_size,
                                       gradient_accumulation_steps,
                                       local_num_epochs,
                                       local_learning_rate,
                                       group_by_length,
                                       ddp)

            print("Initiating the local training of Client_{}".format(client_id))
            client.initiate_local_training(current_epoch=epoch)

            print("Local training starts ... ")
            client.train()

            print("\nTerminating the local training of Client_{}".format(client_id))
            model, local_dataset_len_dict, previously_selected_clients_set, last_client_id = client.terminate_local_training(
                epoch, local_dataset_len_dict, previously_selected_clients_set, config)

            del client

        print("Collecting the weights of clients and performing aggregation")

        client_weights_cache = None
        round_fv_cache = None

        if method == "align":
            print("[subspace_proj] compute fv and subspaces")
            if client_weights_cache is None:
                client_weights_cache = load_client_weights_for_round(
                    selected_clients_set, output_dir, epoch
                )
            if client_weights_cache:
                fv_dict, principal_subspaces = compute_layer_frechet_variance(
                    client_weights_cache,
                    rank=lora_r,
                    device="cuda",
                    use_lowrank=True,
                )
                proj_subspace_cache = principal_subspaces
                proj_conflict_cache = normalize_conflict_scores(fv_dict)
                proj_fv_cache = fv_dict
                round_fv_cache = fv_dict
                if fv_dict:
                    print(f"[SubspaceProj][round {epoch}] FV per layer:")
                    for name in sorted(fv_dict.keys()):
                        print(f"  {name}: {fv_dict[name]:.6f}")
                else:
                    print(f"[SubspaceProj][round {epoch}] No FV computed.")
            else:
                proj_subspace_cache = {}
                proj_conflict_cache = {}
                proj_fv_cache = {}
        

        if method == "align":
            model = ALIGNServer(
                model,
                selected_clients_set,
                output_dir,
                local_dataset_len_dict,
                epoch,
                global_subspaces=proj_subspace_cache,
                layer_conflicts=proj_conflict_cache,
                layer_frechet_variance=proj_fv_cache,
                eps=proj_agg_eps,
                orth_distance_temperature=proj_tem,
            )
        elif method in {"fedavg"}:
            model = FedAvg(model,
                           selected_clients_set,
                           output_dir,
                           local_dataset_len_dict,
                           epoch,
                           )
        else:
            raise ValueError(f"Unknown method: {method}")

        if client_selection_strategy=='subset':
            for tmp_id in selected_clients_set:
                if tmp_id not in prv.keys():
                    prv[tmp_id] = 0
                prv[tmp_id] = epoch
            print(prv)
        new_adapter_weight = get_peft_model_state_dict(
                model, adapter_name='default'
            )
        torch.save(new_adapter_weight, os.path.join(output_dir, str(epoch), "adapter_model.bin"))
        config.save_pretrained(output_dir)

        if dir_align and (epoch + 1) >= dir_align_warmup_rounds:
            import time
            start_time = time.time()
            
            if client_weights_cache is not None:
                client_weights_list = client_weights_cache
            else:
                client_weights_list = []
                print(f"[ALIGN] Loading {len(selected_clients_set)} client weights...")
                load_start = time.time()
                for client_id in selected_clients_set:
                    client_path = os.path.join(
                        output_dir, str(epoch), f"local_output_{client_id}", "pytorch_model.bin"
                    )
                    if os.path.exists(client_path):
                        client_weights = torch.load(client_path, map_location="cpu")
                        client_weights_list.append(client_weights)
                print(f"[ALIGN] Weights loaded in {time.time() - load_start:.2f}s")
                client_weights_cache = client_weights_list
            
            if len(client_weights_list) > 0:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                
                fv_dict = None

                if dir_align:
                    fv_start = time.time()
                    fv_dict, dir_align_subspaces = compute_layer_frechet_variance(
                        client_weights_list,
                        rank=lora_r,
                        device=device,
                        use_lowrank=True
                    )
                    round_fv_cache = fv_dict if fv_dict else round_fv_cache
                    print(f"[ALIGN] FV computed and subspaces extracted for {len(fv_dict)} layers "
                          f"in {time.time() - fv_start:.2f}s")

                if dir_align_subspaces:
                    adjusted_subspaces = {}
                    for layer_name, subspace in dir_align_subspaces.items():
                        target_rank = max(1, min(subspace.shape[1], dir_align_rank))
                        adjusted_subspaces[layer_name] = subspace[:, :target_rank]
                    dir_align_subspaces = adjusted_subspaces
                    print(f"[ALIGN] Subspaces adjusted to fixed rank={dir_align_rank}")
                
                print(f"[ALIGN] Total time: {time.time() - start_time:.2f}s (device: {device})")
        
            else:
                print(f"[ALIGN] Warning: No client weights found for round {epoch}, skipping subspace update")

        eval_loss = global_evaluation(model, val_data_path, generate_and_tokenize_prompt, 1, 'cuda')
        print('communication round: ', epoch, ' the eval loss: ', eval_loss)
        if use_wandb and is_rank0:
            wandb.log({"eval_loss": eval_loss, "comm_round": epoch})
    
if __name__ == "__main__":
    fire.Fire(fl_finetune)
