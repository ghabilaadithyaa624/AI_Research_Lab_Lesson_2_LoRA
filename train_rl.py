"""Lesson 6: 6GB-friendly educational single-update group-relative RL.

This is a GRPO-inspired ON-POLICY policy-gradient lab, NOT the entire production
GRPOTrainer algorithm. It samples G fresh completions at each step, scores
with a verifiable rule, normalizes advantages within that group, and performs
ONE optimizer update. Thus no PPO clipping or reference-policy KL is used.
The single-update gradient is the unclipped on-policy GRPO gradient at ratio=1
under beta=0, before any stale-sample reuse.
"""
import argparse
import csv
import gc
import json
import math
import random
from pathlib import Path

import torch

from rl_utils import load_tasks, validate_tasks, score_completion, group_advantages
from rl_model_utils import load_tokenizer, load_policy, prompt_token_ids, generate_completion, mean_completion_logprob

ROOT=Path(__file__).resolve().parent


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='Qwen/Qwen2.5-0.5B-Instruct')
    p.add_argument('--start-adapter',default='results/dpo_adapter')
    p.add_argument('--output-adapter',default='results/rl_adapter')
    p.add_argument('--steps',type=int,default=20)
    p.add_argument('--group-size',type=int,default=4)
    p.add_argument('--max-new-tokens',type=int,default=16)
    p.add_argument('--learning-rate',type=float,default=5e-6)
    p.add_argument('--seed',type=int,default=86)
    return p.parse_args()


def main():
    args=parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Use your Lesson 2 CUDA-enabled .venv.')
    if args.steps<1 or args.group_size<2 or not (4<=args.max_new_tokens<=64) or args.learning_rate<=0:
        raise SystemExit('Invalid arguments. Need --steps >=1, --group-size >=2, '
                         '--max-new-tokens 4..64 and a positive LR.')
    start=ROOT/args.start_adapter
    out=ROOT/args.output_adapter
    if not (start/'adapter_config.json').is_file():
        raise SystemExit(f'Missing DPO checkpoint at {start}. Copy Lesson 6 into the original project root.')
    if out.resolve()==start.resolve() or out.resolve()==(ROOT/'results/lora_adapter').resolve():
        raise SystemExit('Refusing to overwrite DPO or SFT adapter.')
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'Output directory {out} is nonempty; choose a fresh output location.')
    train=load_tasks(ROOT/'rl_data/train.jsonl')
    val=load_tasks(ROOT/'rl_data/validation.jsonl')
    audit=validate_tasks(train,val)
    print('GPU:',torch.cuda.get_device_name(0))
    print('Starting adapter:',start)
    print('Objective: one fresh rollout group / step, group-relative REINFORCE; KL beta=0')
    print(f'Train tasks: {audit["train"]} | Locked validation tasks: {audit["validation"]}')
    random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    tokenizer=load_tokenizer(args.model)
    policy=load_policy(args.model,start,trainable=True)
    named=[(n,p) for n,p in policy.named_parameters() if p.requires_grad]
    if not named:
        raise RuntimeError('No trainable adapter parameters')
    if any('lora' not in n.lower() for n,_ in named):
        raise RuntimeError('Unexpected non-LoRA trainable parameters')
    print('Trainable parameters:',format(sum(p.numel() for _,p in named),','))
    optimizer=torch.optim.AdamW([p for _,p in named],lr=args.learning_rate)
    scaler=torch.amp.GradScaler('cuda')
    history=[];rollouts=[];updates=0
    torch.cuda.reset_peak_memory_stats()

    for step in range(1,args.steps+1):
        row=random.choice(train)
        prefix_ids=prompt_token_ids(tokenizer,row['prompt'])
        completions=[]
        rewards=[]
        for _ in range(args.group_size):
            token_ids,output_text=generate_completion(policy,tokenizer,prefix_ids,
                                                      max_new_tokens=args.max_new_tokens,sample=True)
            completions.append((token_ids,output_text))
            rewards.append(score_completion(output_text,row['expected']))
        advantages=group_advantages(rewards)
        has_signal=any(abs(a)>1e-7 for a in advantages)
        step_loss=float('nan')
        if has_signal:
            optimizer.zero_grad(set_to_none=True)
            policy.train()
            losses=[]
            for (token_ids,_),advantage in zip(completions,advantages):
                # Each backward pass is serial; we don't retain 4 computation graphs.
                if not token_ids:
                    raise RuntimeError('Generated an empty completion')
                logp=mean_completion_logprob(policy,prefix_ids,token_ids)
                loss=-(advantage/args.group_size)*logp
                if not torch.isfinite(loss).item():
                    raise RuntimeError('Non-finite policy gradient loss')
                scaler.scale(loss).backward()
                losses.append(float(loss.detach()))
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for _,p in named],1.0)
            scaler.step(optimizer);scaler.update()
            updates+=1
            step_loss=sum(losses)
        record={'step':step,'task_id':row['id'],'mean_reward':round(sum(rewards)/len(rewards),5),
                'reward_min':min(rewards),'reward_max':max(rewards),
                'updated':int(has_signal),'group_loss':None if not has_signal else round(step_loss,6)}
        history.append(record)
        rollouts.append({'step':step,'task_id':row['id'],'expected':row['expected'],
                         'samples':[{'response':text,'reward':reward,'advantage':round(adv,5)}
                                    for (_,text),reward,adv in zip(completions,rewards,advantages)]})
        print(f'Step {step:>3} | reward {record["mean_reward"]:.3f} '
              f'| range {min(rewards):.2f}..{max(rewards):.2f} '
              f'| {"UPDATED" if has_signal else "SKIPPED (equal rewards)"}')

    out.parent.mkdir(parents=True,exist_ok=True)
    policy.save_pretrained(out)
    tokenizer.save_pretrained(out)
    results=ROOT/'results'
    results.mkdir(exist_ok=True)
    with (results/'lesson6_history.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    with (results/'lesson6_rollouts.jsonl').open('w',encoding='utf-8') as f:
        for r in rollouts:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    summary={'method':'single-update group-relative on-policy policy gradient (GRPO-inspired)',
             'is_full_grpo':False,'steps':args.steps,'optimizer_updates':updates,
             'skipped_equal_reward_groups':args.steps-updates,'group_size':args.group_size,
             'max_new_tokens':args.max_new_tokens,'learning_rate':args.learning_rate,
             'model':args.model,'start_adapter':str(start),'output_adapter':str(out),
             'max_gpu_memory_allocated_gb':round(torch.cuda.max_memory_allocated()/1024**3,3),
             'limitations':['No KL regularizer or clipped multi-update PPO objective.',
                            'Tiny synthetic arithmetic tasks; no general capability claim.',
                            'A group with equal rewards gives zero learning signal.',
                            'The validation split was not used during training.']}
    (results/'lesson6_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(f'Saved new adapter: {out}')
    print('DPO and original SFT adapters remain untouched.')
    print(f'Optimizer updates: {updates}/{args.steps}')
    print(f'Peak allocated VRAM: {summary["max_gpu_memory_allocated_gb"]:.2f} GB')
    print('Saved results/lesson6_history.csv, lesson6_rollouts.jsonl, lesson6_summary.json')
    if updates==0:
        print('WARNING: No reward variation; this adapter is unchanged. See README troubleshooting.')
    print('Next: run evaluate_rl.py to compare fixed, never-trained-on validation tasks.')
    del policy
    gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
