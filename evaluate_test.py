"""Final test-set comparison for Qwen2.5-0.5B: frozen base vs Lesson 2 LoRA.

Run only after manually reviewing/fixing test data and freezing all choices.
Evaluation is answer-token cross-entropy, not a measure of correctness.
"""
import argparse
import csv
import gc
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT=Path(__file__).resolve().parent


def read_batches(path, tokenizer, max_length):
    examples=[]
    with path.open(encoding='utf-8') as f:
        rows=[json.loads(line) for line in f if line.strip()]
    for idx,row in enumerate(rows, start=1):
        if not isinstance(row.get('instruction'),str) or not isinstance(row.get('response'),str):
            raise ValueError(f'Bad example on line {idx}')
        prefix=tokenizer.apply_chat_template(
            [{'role':'user','content':row['instruction']}],
            tokenize=False,add_generation_prompt=True)
        prompt_ids=tokenizer(prefix,add_special_tokens=False).input_ids
        answer_ids=tokenizer(row['response']+tokenizer.eos_token,add_special_tokens=False).input_ids
        if len(prompt_ids)+len(answer_ids)>max_length:
            raise ValueError(f'Example {idx} exceeds --max-length ({len(prompt_ids)+len(answer_ids)} tokens); increase it')
        ids=prompt_ids+answer_ids
        labels=[-100]*len(prompt_ids)+answer_ids
        target_count=sum(token!=-100 for token in labels[1:])
        if not target_count:
            raise ValueError(f'No scored tokens in example {idx}')
        examples.append({'id':row.get('id',f'row-{idx:03d}'),
                         'category':row.get('category','uncategorized'),
                         'instruction':row['instruction'], 'n':target_count,
                         'ids':torch.tensor([ids],dtype=torch.long,device='cuda'),
                         'labels':torch.tensor([labels],dtype=torch.long,device='cuda')})
    if not examples:
        raise ValueError('Empty test dataset')
    return examples


@torch.inference_mode()
def losses(model, examples):
    model.eval()
    result=[]
    for example in examples:
        with torch.autocast('cuda',dtype=torch.float16):
            value=model(input_ids=example['ids'],labels=example['labels']).loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f'Non-finite loss for {example["id"]}')
        result.append(value)
    return result


def weighted_mean(indices, examples, values):
    tokens=sum(examples[i]['n'] for i in indices)
    return sum(examples[i]['n']*values[i] for i in indices)/tokens, tokens


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct')
    ap.add_argument('--test',default='data/test.jsonl')
    ap.add_argument('--max-length',type=int,default=192)
    ap.add_argument('--adapter',default='results/lora_adapter')
    args=ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is unavailable. Run from your Lesson 2 GPU .venv.')
    dataset=ROOT/args.test
    adapter=ROOT/args.adapter
    if not dataset.is_file() or not adapter.is_dir():
        raise SystemExit('Missing test dataset or LoRA adapter. Copy files into Lesson 2 project.')
    print('GPU:',torch.cuda.get_device_name(0))
    print('Loading tokenizer and preparing untruncated examples...')
    tokenizer=AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token=tokenizer.eos_token
    examples=read_batches(dataset,tokenizer,args.max_length)
    print('Locked test examples:',len(examples))

    base=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.float16).to('cuda')
    base_scores=losses(base,examples)
    del base
    gc.collect()
    torch.cuda.empty_cache()

    adapted_base=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.float16).to('cuda')
    adapted=PeftModel.from_pretrained(adapted_base,str(adapter))
    adapted_scores=losses(adapted,examples)
    del adapted,adapted_base
    gc.collect()
    torch.cuda.empty_cache()

    indexes=list(range(len(examples)))
    base_loss,n_tokens=weighted_mean(indexes,examples,base_scores)
    lora_loss,_=weighted_mean(indexes,examples,adapted_scores)
    by_category={}
    groups=defaultdict(list)
    for index,row in enumerate(examples):
        groups[row['category']].append(index)
    for cat,ids in sorted(groups.items()):
        b,t=weighted_mean(ids,examples,base_scores)
        a,_=weighted_mean(ids,examples,adapted_scores)
        by_category[cat]={'examples':len(ids),'target_tokens':t,
                          'base_loss':round(b,5),'lora_loss':round(a,5),
                          'delta_lora_minus_base':round(a-b,5)}

    output=ROOT/'results'
    output.mkdir(exist_ok=True)
    with (output/'lesson4_test_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f)
        writer.writerow(['id','category','instruction','answer_tokens','base_loss','lora_loss','delta_lora_minus_base'])
        for i,row in enumerate(examples):
            writer.writerow([row['id'],row['category'],row['instruction'],row['n'],
                             round(base_scores[i],5),round(adapted_scores[i],5),
                             round(adapted_scores[i]-base_scores[i],5)])
    report={'model':args.model,'examples':len(examples),'answer_tokens':n_tokens,
            'base_loss':round(base_loss,5),'lora_loss':round(lora_loss,5),
            'delta_lora_minus_base':round(lora_loss-base_loss,5),
            'by_category':by_category,
            'limitations':['Synthetic educational test set: manually review all 45 examples.',
                           'This was not used to train Lesson 2, but cannot establish no overlap with base-model pretraining.',
                           'Reference token loss is not factual correctness, instruction-following, or human preference.',
                           'Do not change or retune the model based on this locked test set.']}
    (output/'lesson4_test_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'\nBASE average answer-token loss: {base_loss:.4f}')
    print(f'LORA average answer-token loss: {lora_loss:.4f}')
    print(f'LORA - BASE delta: {lora_loss-base_loss:+.4f}')
    for cat, item in by_category.items():
        print(f'  {cat} ({item["examples"]}): {item["base_loss"]:.4f} -> {item["lora_loss"]:.4f}; delta {item["delta_lora_minus_base"]:+.4f}')
    print('Saved: results/lesson4_test_comparison.csv')
    print('Saved: results/lesson4_test_summary.json')
    print('Caution: 45 synthetic questions and token loss alone cannot establish broad model quality.')


if __name__=='__main__':
    main()
