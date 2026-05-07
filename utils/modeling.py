from typing import Iterable, List, Optional, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


_AUTO_TARGET_SENTINEL = "auto"
_ATTN_TARGET_CANDIDATES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)
_MLP_TARGET_CANDIDATES = (
    "gate_proj",
    "up_proj",
    "down_proj",
)


def load_tokenizer(base_model: str, padding_side: str = "left"):
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})
    tokenizer.padding_side = padding_side
    return tokenizer


def load_causal_lm(
    base_model: str,
    device_map="auto",
    torch_dtype: Optional[torch.dtype] = torch.float16,
    load_in_8bit: bool = False,
):
    kwargs = {
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype
    if load_in_8bit:
        kwargs["load_in_8bit"] = True
    return AutoModelForCausalLM.from_pretrained(base_model, **kwargs)


def configure_tokenizer_and_model(tokenizer, model) -> None:
    if tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if tokenizer.bos_token_id is not None:
        model.config.bos_token_id = tokenizer.bos_token_id
    if tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id


def resolve_lora_target_modules(model, requested: Optional[Sequence[str]] = None) -> List[str]:
    requested = list(requested or [])
    if requested and not (len(requested) == 1 and requested[0].lower() == _AUTO_TARGET_SENTINEL):
        return requested

    available = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    targets = [name for name in _ATTN_TARGET_CANDIDATES if name in available]
    if len(targets) >= 2:
        return targets

    fallback = [name for name in _ATTN_TARGET_CANDIDATES + _MLP_TARGET_CANDIDATES if name in available]
    if fallback:
        return fallback

    raise ValueError(
        "Could not infer LoRA target modules automatically. "
        "Please pass --lora_target_modules explicitly."
    )


def extract_response_text(decoded_text: str, prompter, prompt: Optional[str] = None) -> str:
    response_split = prompter.template.get("response_split")
    if response_split and response_split in decoded_text:
        return decoded_text.split(response_split, 1)[1].strip()
    if prompt and decoded_text.startswith(prompt):
        return decoded_text[len(prompt):].strip()
    return decoded_text.strip()


def extract_response_batch(decoded_texts: Iterable[str], prompter, prompts: Optional[Sequence[str]] = None) -> List[str]:
    decoded_list = list(decoded_texts)
    prompt_list = list(prompts) if prompts is not None else [None] * len(decoded_list)
    return [
        extract_response_text(decoded_text, prompter, prompt)
        for decoded_text, prompt in zip(decoded_list, prompt_list)
    ]
