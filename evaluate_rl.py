"""Frozen held-out comparison: DPO starting adapter vs Lesson 6 RL adapter.

Inference is deterministic (greedy). Do NOT optimize hyperparameters from the
validation results; otherwise create a NEW independent evaluation split.
"""
import argparse
import gc
import json
from pathlib import Path

import torch
from rl_utils import load_tasks, validate_tasks, score_completion, exact_correct, numeric_correct
from rl_model_utils import load_tokenizer, load_policy, prompt_token_ids, generate_completion

ROOT=Path(__file__).resolve().parent


def evaluate(model_name, tokenizer, adapter_path, tasks, max_new_tokens):
    model=load_policy(model_name,adapter_path,trainable=False)
    model.eval()
    output=[]
    for i,row in enumerate(tasks,1):
        _,reply=generate_completion(model,tokenizer,prompt_token_ids(tokenizer,row['prompt']),
                                    max_new_tokens=max_new_tokens,sample=False)
        output.append({'id':row['id'],'expected':row['expected'],'response':reply,
                       'score':score_completion(reply,row['expected']),
                       'exact_correct':exact_correct(reply,row['expected']),
                       'numeric_correct':numeric_correct(reply,row['expected'])})
        if i%6==0:print(f'  Scored {i}/{len(tasks)} prompts')
    del model
    gc.collect();torch.cuda.empty_cache()
    return output


def summarize(rows):
    n=len(rows)
    return {'questions':n,'mean_rule_reward':sum(r['score'] for r in rows)/n,
            'exact_format_correct':sum(r['exact_correct'] for r in rows)/n,
            'numeric_correct':sum(r['numeric_correct'] for r in rows)/n}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--start-adapter',default='results/dpo_adapter')
    p.add_argument('--rl-adapter',default='results/rl_adapter')
    p.add_argument('--max-new-tokens',type=int,default=16)
    args=p.parse_args()
    if not torch.cuda.is_available():raise SystemExit('CUDA unavailable')
    for path in (args.start_adapter,args.rl_adapter):
        if not (ROOT/path/'adapter_config.json').is_file():
            raise SystemExit(f'Missing adapter: {ROOT/path}')
    train=load_tasks(ROOT/'rl_data/train.jsonl')
    val=load_tasks(ROOT/'rl_data/validation.jsonl')
    validate_tasks(train,val)
    tokenizer=load_tokenizer(args.model)
    print('GPU:',torch.cuda.get_device_name(0))
    print('Held-out problems:',len(val))
    print('Evaluating the SAME prompts deterministically, models loaded sequentially.')
    print('DPO baseline:')
    before=evaluate(args.model,tokenizer,ROOT/args.start_adapter,val,args.max_new_tokens)
    print('RL adapter:')
    after=evaluate(args.model,tokenizer,ROOT/args.rl_adapter,val,args.max_new_tokens)
    baseline=summarize(before);optimized=summarize(after)
    print('\nMetric                    DPO before       RL after')
    for metric in ('mean_rule_reward','exact_format_correct','numeric_correct'):
        print(f'{metric:25} {baseline[metric]:.3f}            {optimized[metric]:.3f}')
    report={'baseline':baseline,'after_rl':optimized,
            'delta_mean_rule_reward':optimized['mean_rule_reward']-baseline['mean_rule_reward'],
            'limitations':['18 small synthetic validation examples.',
                           'Greedy decoding measures one deterministic output per problem.',
                           'This compares rule-following, not general intelligence.',
                           'Do not select/tune checkpoints on this split and claim independent testing.']}
    results=ROOT/'results';results.mkdir(exist_ok=True)
    (results/'lesson6_evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (results/'lesson6_comparison.jsonl').open('w',encoding='utf-8') as f:
        for b,a in zip(before,after):
            f.write(json.dumps({'id':b['id'],'expected':b['expected'],
                                'before':b['response'],'after':a['response'],
                                'before_reward':b['score'],'after_reward':a['score']},
                               ensure_ascii=False)+'\n')
    print('Saved results/lesson6_evaluation.json and results/lesson6_comparison.jsonl')
    print('Do not infer broad model improvement from this toy benchmark.')

if __name__=='__main__':main()
