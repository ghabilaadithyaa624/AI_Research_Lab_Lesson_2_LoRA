"""Small GPU helpers for on-policy generation and completion-only scoring.

A single fresh sample group is used for a single optimizer update; there is no
old-policy reuse, PPO multi-epoch clipping, or reference-model KL constraint.
"""
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_policy(model_name, adapter_path, trainable=False):
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to('cuda')
    base.config.use_cache = False
    if trainable:
        # Both methods have existed across Transformers versions; use current one where present.
        if hasattr(base, 'activation_checkpointing_enable'):
            base.activation_checkpointing_enable()
        else:
            base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    policy = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=trainable)
    if trainable:
        # Rollouts are collected in eval mode; remove train/eval dropout mismatch.
        for module in policy.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
    return policy


def prompt_token_ids(tokenizer, prompt):
    prefix = tokenizer.apply_chat_template(
        [{'role':'user','content':prompt}], tokenize=False, add_generation_prompt=True)
    ids = tokenizer(prefix, add_special_tokens=False).input_ids
    if not ids:
        raise ValueError('Empty prompt after tokenization')
    return ids


@torch.no_grad()
def generate_completion(model, tokenizer, prompt_ids, max_new_tokens=16, sample=True):
    model.eval()
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device='cuda')
    # top_k=0, top_p=1, T=1 remove filtering/temperature distortions;
    # samples are drawn from the actual old policy used in the gradient step.
    kwargs = dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                  max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
                  eos_token_id=tokenizer.eos_token_id, use_cache=True)
    if sample:
        kwargs.update(do_sample=True,temperature=1.0,top_k=0,top_p=1.0)
    else:
        kwargs.update(do_sample=False)
    output = model.generate(**kwargs)
    completion_ids = output[0, len(prompt_ids):].tolist()
    text = tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
    return completion_ids, text


def mean_completion_logprob(model, prompt_ids, completion_ids):
    """Differentiable mean of COMPLETION token log-probabilities only."""
    if not completion_ids:
        raise ValueError('Cannot train on empty completion')
    all_ids = prompt_ids + completion_ids
    if len(all_ids) < 2:
        raise ValueError('Cannot shift fewer than 2 tokens')
    ids = torch.tensor([all_ids],dtype=torch.long,device='cuda')
    model.config.use_cache = False
    with torch.autocast('cuda', dtype=torch.float16):
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1]
    # Force FP32 log-softmax for numerical stability.
    target = ids[:,1:]
    logps = F.log_softmax(logits.float(),dim=-1)
    selected = logps.gather(-1,target.unsqueeze(-1)).squeeze(-1)
    # first generated token is predicted by final prompt position
    start = len(prompt_ids)-1
    return selected[:,start:].mean()
