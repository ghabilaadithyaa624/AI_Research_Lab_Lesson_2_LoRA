"""Compare SFT and DPO adapters on held-out *preference pairs*, not Lesson 4 test.

This uses the original SFT adapter as a frozen reference and scores the
change in relative chosen/rejected log-probability under DPO training.
"""
import argparse
import gc
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from dpo_utils import load_pairs, tokenize_pairs, reference_scores

ROOT=Path(__file__).resolve().parent


def get_scores(model_name,adapter,examples):
    base=AutoModelForCausalLM.from_pretrained(model_name,dtype=torch.float16).to('cuda')
    base.config.use_cache=False
    model=PeftModel.from_pretrained(base,str(adapter),is_trainable=False)
    scores=reference_scores(model,examples)
    del model,base
    gc.collect();torch.cuda.empty_cache()
    return scores


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct')
    ap.add_argument('--sft-adapter',default='results/lora_adapter')
    ap.add_argument('--dpo-adapter',default='results/dpo_adapter')
    ap.add_argument('--max-length',type=int,default=192)
    ap.add_argument('--beta',type=float,default=0.1)
    args=ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable.')
    for path in (ROOT/args.sft_adapter,ROOT/args.dpo_adapter):
        if not (path/'adapter_config.json').is_file():
            raise SystemExit(f'Missing adapter: {path}')
    tokenizer=AutoTokenizer.from_pretrained(args.model)
    rows=load_pairs(ROOT/'preference_data/validation.jsonl')
    examples=tokenize_pairs(rows,tokenizer,args.max_length)
    print('GPU:',torch.cuda.get_device_name(0))
    print('Held-out preference pairs:',len(examples))
    print('Scoring frozen SFT reference...')
    ref=get_scores(args.model,ROOT/args.sft_adapter,examples)
    print('Scoring DPO policy...')
    new=get_scores(args.model,ROOT/args.dpo_adapter,examples)
    import torch.nn.functional as F
    result=[]
    for row,(rc,rr),(pc,pr) in zip(examples,ref,new):
        gap=args.beta*((pc-pr)-(rc-rr))
        result.append({'id':row['id'],'logp_reference_chosen':round(rc,5),
                       'logp_reference_rejected':round(rr,5),'logp_dpo_chosen':round(pc,5),
                       'logp_dpo_rejected':round(pr,5),
                       'implicit_reward_gap':round(gap,5),
                       'dpo_loss':round(F.softplus(torch.tensor(-gap)).item(),5)})
    summary={'pairs':len(result),'beta':args.beta,
             'mean_dpo_loss':sum(x['dpo_loss'] for x in result)/len(result),
             'mean_implicit_reward_gap':sum(x['implicit_reward_gap'] for x in result)/len(result),
             'implicit_reward_pair_accuracy':sum(x['implicit_reward_gap']>0 for x in result)/len(result),
             'details':result}
    out=ROOT/'results';out.mkdir(exist_ok=True)
    (out/'lesson5_evaluation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Validation mean DPO loss:',round(summary['mean_dpo_loss'],4))
    print('Validation implicit reward gap:',round(summary['mean_implicit_reward_gap'],4))
    print('Validation implicit reward pair accuracy:',f"{summary['implicit_reward_pair_accuracy']:.1%}")
    print('Saved: results/lesson5_evaluation.json')
    print('Caution: synthetic preference pairs do not demonstrate general answer quality.')

if __name__=='__main__':
    main()
