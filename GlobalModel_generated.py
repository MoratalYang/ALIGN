import os

import fire
import torch
import transformers
import json
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import random
from tqdm import tqdm

from peft import (
    PeftModel,
    LoraConfig,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)

from transformers import GenerationConfig
from utils.modeling import (
    configure_tokenizer_and_model,
    extract_response_batch,
    extract_response_text,
    load_causal_lm,
    load_tokenizer,
)
from utils.prompter import Prompter
if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

try:
    if torch.backends.mps.is_available():
        device = "mps"
except:
    pass

class EvalDataset(Dataset):
    def __init__(self, file, prompter, tokenizer, max_len=512):
        self.prompter = prompter
        self.tokenizer = tokenizer
        with open(file, 'r') as f:
            self.data = f.readlines()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        line = self.data[idx]
        line = line.strip()
        ques = json.loads(line)
        sample = ques['instruction']
        prompt = self.prompter.generate_prompt(sample, None)
        return prompt, sample

def writeFile(s, path):
    with open(path,'a+',encoding='utf-8') as f1:
        f1.write(s+'\n')

def main(
    load_8bit: bool = False,
    base_model: str = './model/Llama-2-7b-hf',
    lora_weights_path: str = "",
    lora_config_path: str= "",
    prompt_template: str = "",
    output_file: str="",
    test_file: str="",
    batched: bool = True,
    weight: float = 0.5,
    input_file: str="",
    auto: bool = False,
    half: bool = True,
    max_weight: float = -1,
    instance_num: int = 5,
    emb_type: str="last",
):
    base_model = base_model or os.environ.get("BASE_MODEL", "")
    assert (
        base_model
    ), "Please specify a --base_model, e.g. --base_model='huggyllama/llama-7b'"

    prompter = Prompter(prompt_template)
    tokenizer = load_tokenizer(base_model, padding_side="left")
    gpu_count = torch.cuda.device_count()

    if not lora_weights_path:
        model = load_causal_lm(
            base_model,
            device_map="auto",
            torch_dtype=torch.float16,
        )
    elif not lora_weights_path.endswith(".bin"):
        if device == "cuda":
            model = load_causal_lm(
                base_model,
                device_map="auto",
                torch_dtype=torch.float16,
                load_in_8bit=load_8bit,
            )
            model = PeftModel.from_pretrained(
                model,
                lora_weights_path,
                torch_dtype=torch.float16,
            )
        elif device == "mps":
            model = load_causal_lm(
                base_model,
                device_map={"": device},
                torch_dtype=torch.float16,
            )
            model = PeftModel.from_pretrained(
                model,
                lora_weights_path,
                device_map={"": device},
                torch_dtype=torch.float16,
            )
        else:
            model = load_causal_lm(
                base_model,
                device_map={"": device},
                torch_dtype=None,
            )
            model = PeftModel.from_pretrained(
                model,
                lora_weights_path,
                device_map={"": device},
            )
    else:
        model = load_causal_lm(
            base_model,
            device_map="auto",
            torch_dtype=torch.float16,
            load_in_8bit=load_8bit,
        )
        model = prepare_model_for_kbit_training(model)
        config = LoraConfig.from_pretrained(lora_config_path)
        if gpu_count<3:
            print(gpu_count)
            lora_weights = torch.load(lora_weights_path,map_location=lambda storage, loc: storage.cuda(0))
        else:
            lora_weights = torch.load(lora_weights_path)
        model = PeftModel(model, config)
        
        set_peft_model_state_dict(model,lora_weights,"default")
        model.set_adapter('default')
        del lora_weights

    configure_tokenizer_and_model(tokenizer, model)

    if not load_8bit:
        model.half()

    model.eval()


    def evaluate(
        instruction,
        input=None,
        temperature=0.1,
        top_p=0.75,
        top_k=40,
        num_beams=4,
        max_new_tokens=80,
        stream_output=True,
        input_ids=None,
        attention_mask=None,
        **kwargs,
    ):
        if input_ids is not None:
            input_ids = input_ids.to(device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
        else:
            prompt = prompter.generate_prompt(instruction, input)
            inputs = tokenizer(prompt, return_tensors="pt")
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
        generation_config = GenerationConfig(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            num_beams=num_beams,
            **kwargs,
        )

        generate_params = {
            "input_ids": input_ids,
            "generation_config": generation_config,
            "return_dict_in_generate": True,
            "output_scores": True,
            "max_new_tokens": max_new_tokens,
        }
        with torch.no_grad():
            generation_output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=True,
                max_new_tokens=max_new_tokens,
            )
        if len(generation_output.sequences) ==1:
            s = generation_output.sequences[0]
            output = tokenizer.decode(s, skip_special_tokens=True)
            ans = extract_response_text(output, prompter, prompt=prompt if input_ids is None else None)
        else:
            s = generation_output.sequences.cpu()
            output = tokenizer.batch_decode(s, skip_special_tokens=True)
            ans = extract_response_batch(output, prompter)
        return ans

    def get_weight(sample, lists, num=5, w=0.5, emb_type='last'):
        model.set_adapter('local')
        print('selected num: ', num)
        samples = random.sample(lists, num)
        sample_list = [samples[i]['instruction'] for i in range(num) ]
        sample_list.append(sample)
        prompt = [prompter.generate_prompt(t, None) for t in sample_list]
        with torch.no_grad():
            inputs = tokenizer(prompt, return_tensors="pt", padding=True)
            input_ids = inputs["input_ids"]
            attention_mask=inputs["attention_mask"]
            outputs = model(input_ids=input_ids, attention_mask=attention_mask,output_hidden_states=True, return_dict=True)
            if emb_type == 'avg':
                print("emb type avg")
                emb = torch.mean(outputs.hidden_states[-1], dim=1)
            elif emb_type == 'last':
                print("emb type last")
                emb = outputs.hidden_states[-1][:,-1,:]
            embs = emb.cpu()
        cans = embs[-1,:]
        for i in range(num):
            refs = embs[i,:]
            if i==0:
                outs = torch.cosine_similarity(cans,refs,dim=0)
            else:
                outs += torch.cosine_similarity(cans,refs,dim=0)
        outs /= num
        outs *= w
        model.set_adapter('default')
        return outs
            

    save = output_file#'out/eval_test.jsonl'
    if batched:
        eval_dataset = EvalDataset(test_file, prompter, tokenizer)
        dataloader = DataLoader(eval_dataset, batch_size=2, shuffle=False)
        all_res = []
        for prompts, text in tqdm(dataloader):
            inputs = tokenizer(prompts, return_tensors="pt", padding=True)
            input_ids = inputs["input_ids"]
            attention_mask = inputs["attention_mask"]
            res = evaluate(None, input_ids=input_ids, attention_mask=attention_mask)
            all_res.extend(res)

    if auto:
        lists = json.load(open(input_file))
    lines = open(test_file).readlines()
    count=0
    for i,line in enumerate(lines):
        line = line.strip()
        ques = json.loads(line)

        if auto:
            tmpw = 0.5 if half else 1
            if max_weight >0 :
                tmpw = max_weight
            weight = get_weight(ques['instruction'], lists, num=instance_num, w=tmpw, emb_type=emb_type)
            if i==0:
                print("******************", weight,"****************************")
            model.set_local(['local'], [weight,1-weight])
        if not batched:
            res = evaluate(ques['instruction'])
        else:
            res = all_res[i]
        if auto:
            model.unset_local()
        tmp = {}
        tmp['text'] = ques['instruction']
        tmp['answer'] = res
        tmp['category'] = ques['category']
        writeFile(json.dumps(tmp, ensure_ascii=False), save)
        count = count+1
        print('num:', count)
        print("Instruction:", tmp['text'])
        print("Response:", tmp['answer'])
        print("*****************************************************")



if __name__ == "__main__":
    fire.Fire(main)
