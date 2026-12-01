"""Common DPO scoring. The score is the SUM of completion-token log probabilities.

This matches the educational Lesson 2 tokenizer/prompt format and deliberately
excludes user-prompt tokens from loss/reward calculations.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def load_pairs(path):
    with Path(path).open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f'No preference pairs: {path}')
    return rows


def tokenize_pairs(rows, tokenizer, max_length):
    result = []
    for row in rows:
        prefix = tokenizer.apply_chat_template(
            [{'role':'user','content':row['prompt']}],
            tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prefix, add_special_tokens=False).input_ids
        candidate = {}
        for which in ('chosen', 'rejected'):
            answer_ids = tokenizer(row[which] + tokenizer.eos_token, add_special_tokens=False).input_ids
            total = len(prompt_ids) + len(answer_ids)
            if total > max_length:
                raise ValueError(f"{row['id']} {which}: {total} tokens > max-length {max_length}; "
                                 'shorten response or increase --max-length; never silently truncate')
            if not answer_ids or not prompt_ids:
                raise ValueError(f"{row['id']} {which}: no prompt/answer tokens")
            candidate[which] = {
                'ids': torch.tensor([prompt_ids + answer_ids], dtype=torch.long),
                'labels': torch.tensor([[-100]*len(prompt_ids) + answer_ids], dtype=torch.long),
            }
        result.append({'id':row['id'], 'prompt':row['prompt'], **candidate})
    return result


def sequence_logprob(model, sequence, device='cuda'):
    ids = sequence['ids'].to(device)
    labels = sequence['labels'].to(device)
    # Feed one example at a time, avoiding padding and redundant prompt scoring.
    with torch.autocast('cuda', dtype=torch.float16):
        outputs = model(input_ids=ids, use_cache=False)
    logits = outputs.logits[:, :-1].float()
    targets = labels[:, 1:]
    mask = targets.ne(-100)
    safe_targets = targets.masked_fill(~mask, 0)
    selected = F.log_softmax(logits, dim=-1).gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    logp = (selected * mask).sum()
    return logp


@torch.no_grad()
def reference_scores(model, examples, device='cuda'):
    model.eval()
    scores = []
    for pair in examples:
        chosen = float(sequence_logprob(model, pair['chosen'], device).item())
        rejected = float(sequence_logprob(model, pair['rejected'], device).item())
        scores.append((chosen, rejected))
    return scores


def summarize_preference(model, pairs, reference, beta, device='cuda'):
    """Returns held-out DPO loss and implicit reward accuracy vs frozen SFT."""
    model.eval()
    vals = []
    with torch.no_grad():
        for row,(rc,rr) in zip(pairs,reference):
            c = sequence_logprob(model, row['chosen'], device).item()
            r = sequence_logprob(model, row['rejected'], device).item()
            reward_gap = beta * ((c-r)-(rc-rr))
            dpo_loss = F.softplus(torch.tensor(-reward_gap)).item()
            vals.append((dpo_loss, reward_gap))
    if not vals:
        raise ValueError('No held-out examples')
    return {'pairs':len(vals), 'mean_dpo_loss':sum(x[0] for x in vals)/len(vals),
            'mean_implicit_reward_gap':sum(x[1] for x in vals)/len(vals),
            'implicit_reward_pair_accuracy':sum(x[1] > 0 for x in vals)/len(vals)}
