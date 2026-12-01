"""Educational offline DPO on a 6 GB GPU, starting from Lesson 2 SFT LoRA.

To avoid fitting TWO copies of Qwen in VRAM, compute and freeze the reference
SFT log-probabilities before optimization. This is valid because the preference
pairs are static. New LoRA policy starts from exactly the Lesson 2 SFT adapter.
"""
import argparse
import csv
import gc
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from dpo_utils import load_pairs, tokenize_pairs, reference_scores, sequence_logprob, summarize_preference
from validate_preferences import validate, read_pairs

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen2.5-0.5B-Instruct')
    parser.add_argument('--sft-adapter', default='results/lora_adapter')
    parser.add_argument('--output-adapter', default='results/dpo_adapter')
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--max-length', type=int, default=192)
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval-every', type=int, default=5)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is unavailable. Reuse your GPU-enabled Lesson 2 .venv.')
    if args.steps < 1 or args.max_length < 32 or args.beta <= 0 or args.learning_rate <= 0:
        raise SystemExit('Invalid arguments.')
    adapter_path = ROOT / args.sft_adapter
    if not (adapter_path / 'adapter_config.json').is_file():
        raise SystemExit(f'Missing original SFT LoRA at {adapter_path}. Copy files into your Lesson 2 folder.')
    output_dir = ROOT / args.output_adapter
    if output_dir.resolve() == adapter_path.resolve():
        raise SystemExit('Refusing to overwrite original SFT adapter.')
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f'Output directory is nonempty: {output_dir}. Move/rename before retraining.')

    train_rows = read_pairs(ROOT/'preference_data/train.jsonl')
    validation_rows = read_pairs(ROOT/'preference_data/validation.jsonl')
    validate(train_rows, validation_rows)
    random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    print('GPU:',torch.cuda.get_device_name(0))
    print('SFT reference:',adapter_path)
    print('Training method: offline DPO with cached FROZEN SFT reference log-probabilities')
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train = tokenize_pairs(train_rows, tokenizer, args.max_length)
    val = tokenize_pairs(validation_rows, tokenizer, args.max_length)
    print('Training preference pairs:',len(train),'| Held-out preference pairs:',len(val))

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16).to('cuda')
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    policy = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=True)
    for n,p in policy.named_parameters():
        if p.requires_grad and 'lora' not in n.lower():
            raise RuntimeError('Unexpected trainable non-LoRA parameter: '+n)
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    if not trainable:
        raise RuntimeError('No trainable LoRA parameters!')
    print('Trainable LoRA parameters:',format(trainable,','))
    print('Precomputing frozen SFT reference log-probabilities (no second model in VRAM)...')
    train_ref = reference_scores(policy, train)
    val_ref = reference_scores(policy, val)
    # Freeze reference as numeric values; policy parameters will move thereafter.
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],lr=args.learning_rate)
    scaler = torch.amp.GradScaler('cuda')
    history=[]
    for step in range(1,args.steps+1):
        idx = random.randrange(len(train))
        row = train[idx]
        rc,rr = train_ref[idx]
        policy.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            chosen_logp = sequence_logprob(policy, row['chosen'])
            rejected_logp = sequence_logprob(policy, row['rejected'])
            # Standard DPO sigmoid objective. No gradients flow into cached SFT scores.
            scaled_margin = args.beta * ((chosen_logp-rejected_logp)-(rc-rr))
            loss = F.softplus(-scaled_margin)
        if not torch.isfinite(loss).item():
            raise RuntimeError(f'Non-finite DPO loss at step {step}')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad],1.0)
        scaler.step(optimizer);scaler.update()
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            metrics=summarize_preference(policy,val,val_ref,args.beta)
            history.append({'step':step, 'batch_dpo_loss':round(float(loss.detach()),6),
                            'validation_dpo_loss':round(metrics['mean_dpo_loss'],6),
                            'validation_reward_gap':round(metrics['mean_implicit_reward_gap'],6),
                            'validation_reward_accuracy':round(metrics['implicit_reward_pair_accuracy'],6)})
            print(f"Step {step:>3} | batch DPO loss {float(loss.detach()):.3f} | "
                  f"val DPO loss {metrics['mean_dpo_loss']:.3f} | "
                  f"val reward accuracy {metrics['implicit_reward_pair_accuracy']:.1%}")
    output_dir.parent.mkdir(parents=True,exist_ok=True)
    policy.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    output=ROOT/'results';output.mkdir(exist_ok=True)
    with (output/'lesson5_history.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]));writer.writeheader();writer.writerows(history)
    summary={'steps':args.steps,'train_pairs':len(train),'validation_pairs':len(val),
             'model':args.model, 'start_adapter':str(adapter_path),
             'output_adapter':str(output_dir),'beta':args.beta,'learning_rate':args.learning_rate,
             'last_validation':history[-1],
             'limitations':['Synthetic preferences: preference quality is not independently established.',
                            'Small held-out set; no broad generalization claim.',
                            'Loss/implicit reward accuracy do not prove factual correctness or user preference.',
                            'This output should not be judged/tuned using the locked Lesson 4 test set.']}
    (output/'lesson5_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('Saved new DPO adapter:',output_dir)
    print('Original SFT adapter remains unchanged:',adapter_path)
    print('Saved: results/lesson5_history.csv and results/lesson5_summary.json')
    print('Synthetic toy preferences; do not infer real-world model improvement.')
    del policy,base
    gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    main()
