from typing import Dict, List
from t5.evaluation import metrics
import tqdm
import json
import os, random
import numpy as np

os.environ["PYTHONHASHSEED"] = "0"
random.seed(0)
np.random.seed(0)

def read_list(file,k):
    dic={}
    lines=open(file).readlines()
    for line in lines:
        line = line.strip()
        data = json.loads(line)
        if data['category'] not in dic.keys():
            dic[data['category']] = []
        tmpd=data[k]
        if data[k].endswith('</s>'):
            tmpd = data[k].split('</s>')[0]
        dic[data['category']].append(tmpd)
    return dic

def rouge_fn(targets: List[List[str]], predictions: List[str]) -> Dict[str, float]:
  rouge_types = ["rouge1", "rouge2", "rougeLsum"]
  max_references = {rouge_type: [] for rouge_type in rouge_types}
  for targ_for_resp, resp in tqdm.tqdm(zip(targets, predictions), total=len(targets)):
    resp_scores = [metrics.rouge([t], [resp]) for t in targ_for_resp]
    for rouge_type in rouge_types:
      best_score_index = max(range(len(resp_scores)), key=lambda x: resp_scores[x][rouge_type])
      best_ref = targ_for_resp[best_score_index]
      max_references[rouge_type].append(best_ref)
  results = {}
  for rouge_type in rouge_types:
    results[rouge_type] = metrics.rouge(max_references[rouge_type], predictions)[rouge_type]
  return results

def rouge(targets, predictions):
    results = metrics.rouge(targets, predictions)
    return results

def get_result(targets, predictions, save):
    results = {}
    total_target=[]
    total_pre=[]
    for k in targets.keys():
        result = rouge(targets[k], predictions[k])
        results[k] = result
        total_target.extend(targets[k])
        total_pre.extend(predictions[k])
    results['total'] = rouge(total_target, total_pre)
    print(results)
    with open(save, 'w') as f:
        f.write(json.dumps(results, indent=2, ensure_ascii=False))

targets = read_list('./data/dataset1/flan_test_200_selected_nstrict_1.jsonl', 'output')

file_name=""
para_name=file_name[5:]
predictions = read_list(f'./result/{file_name}.jsonl', 'answer')
get_result(targets, predictions, f'./result/result_{para_name}.json')
